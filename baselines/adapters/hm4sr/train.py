"""Train and evaluate HM4SR for one dataset and seed (the runs behind Table 3).

Runs the official model (recbole_model/HM4SR.py of the patched checkout) with the
official RecBole trainer: validation NDCG@10 selects the checkpoint and stops training
(patience 10); the test split is evaluated once on the best checkpoint. Before
training, the text/image rows the model will look up are checked against vlm_emb.npy
for 500 random items. Writes to <work_dir>/results/:

  <dataset>_s<seed>.json            valid/test metrics, best epoch, epochs run, params
  <dataset>_s<seed>_test_ranks.csv  user_token,item_token,rank  (0-based full-catalogue
                                    rank = number of items scored strictly higher; padding
                                    excluded; the metrics recomputed from it equal RecBole's)

Run `prepare.py` first. Needs a GPU (the upstream model code places tensors on 'cuda'
directly); choose it with CUDA_VISIBLE_DEVICES.
  python -m baselines.adapters.hm4sr.train --dataset beauty --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from baselines.adapters.common import processed_name, resolve
from baselines.adapters.hm4sr.upstream import checkpoint_encoders, gpu_config, use_fork


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["beauty", "toys", "games", "home", "microlens"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None, help="RecBole YAML; default configs/baselines/hm4sr_<dataset>.yaml")
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--work_dir", default="baselines/work/hm4sr")
    ap.add_argument("--hidden_size", type=int, default=None,
                    help="width check of the appendix (128 / 256); default: the config's 64")
    ap.add_argument("--epochs", type=int, default=None, help="override the config's epoch cap")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="activation checkpointing of the three Transformer encoders (memory only)")
    ap.add_argument("--mem_frac", type=float, default=None, help="optional per-process GPU memory cap")
    ap.add_argument("--no_ranks", action="store_true")
    ap.add_argument("--summary_dir", default="baselines/work/results",
                    help="also write the uniform <model>_<dataset>_s<seed>.json summary here")
    return ap.parse_args(argv)


def assert_aligned(model, dataset, vlm, n_probe=500, seed=0):
    tok = dataset.field2id_token[dataset.iid_field]
    rng = np.random.default_rng(seed)
    probe = rng.choice(np.arange(1, len(tok)), size=min(n_probe, len(tok) - 1), replace=False)
    our = np.array([int(tok[i]) for i in probe])
    t = model.txt_embedding.weight.detach().cpu().numpy()
    i = model.img_embedding.weight.detach().cpu().numpy()
    assert np.allclose(t[probe], vlm[our, 0], atol=1e-6), "text rows not aligned with items"
    assert np.allclose(i[probe], vlm[our, 1], atol=1e-6), "image rows not aligned with items"
    return int(len(probe))


def dump_ranks(model, test_data, device, path):
    """0-based strict-greater rank of each test target over the full catalogue."""
    import torch

    model.eval()
    ds = test_data._dataset
    rows = []
    with torch.no_grad():
        for interaction, _h, pos_u, pos_i in test_data:
            interaction = interaction.to(device)
            sc = model.full_sort_predict(interaction).view(-1, ds.item_num)
            sc[:, 0] = -float("inf")
            pu, pi = pos_u.to(device), pos_i.to(device)
            tgt = sc[pu, pi]
            r = (sc[pu] > tgt.unsqueeze(1)).sum(1).cpu().numpy()
            us = ds.id2token(ds.uid_field, interaction[ds.uid_field][pu].cpu().numpy())
            its = ds.id2token(ds.iid_field, pi.cpu().numpy())
            rows.extend(zip(us, its, r.tolist()))
    with open(path, "w") as f:
        f.write("user_token,item_token,rank\n")
        for u, it, r in rows:
            f.write(f"{u},{it},{r}\n")
    r = np.array([x[2] for x in rows])
    return {"n": len(r), "ndcg@10": float(np.where(r < 10, 1 / np.log2(r + 2), 0).mean())}


def write_summary(summary_dir, model, dataset, seed, payload):
    """Uniform per-run summary read by baselines/collect_results.py."""
    d = resolve(summary_dir)
    d.mkdir(parents=True, exist_ok=True)
    summary = {"model": model, "dataset": dataset, "seed": seed,
               "valid": payload["valid"], "test": payload["test"],
               "best_epoch": payload.get("best_epoch"), "epochs_run": payload.get("epochs_run")}
    (d / f"{model.lower()}_{dataset}_s{seed}.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    a = parse(argv)
    name = processed_name(a.dataset)
    work = resolve(a.work_dir)
    config_file = resolve(a.config or f"configs/baselines/hm4sr_{a.dataset}.yaml")
    vlm_path = resolve(a.processed_root) / name / "vlm_emb.npy"
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    use_fork("HM4SR")
    os.chdir(work)  # HM4SR.py opens ./dataset/<name>/{txt_emb,img_emb,cat}.pt, interval_num, minmax_num

    import torch
    from logging import getLogger
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_trainer, init_logger, init_seed
    from recbole_model.HM4SR import HM4SR

    tag = "" if a.hidden_size in (None, 64) else f"_h{a.hidden_size}"
    run = f"{a.dataset}{tag}_s{a.seed}"
    t0 = time.time()
    config_dict = {"seed": a.seed, "data_path": str(work / "dataset") + "/",
                   "checkpoint_dir": str(work / "saved" / run), **gpu_config(None)}
    if a.hidden_size is not None:
        config_dict["hidden_size"] = a.hidden_size
    if a.epochs is not None:
        config_dict["epochs"] = a.epochs
    sys.argv = sys.argv[:1]  # RecBole would otherwise parse our --key=value flags as config
    config = Config(model=HM4SR, dataset=name, config_file_list=[str(config_file)], config_dict=config_dict)
    if a.mem_frac and config["device"].type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = HM4SR(config, train_data._dataset).to(config["device"])
    n_checked = assert_aligned(model, dataset, np.load(vlm_path))
    if a.grad_ckpt:
        checkpoint_encoders((model.item_seq, model.txt_seq, model.img_seq))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("HM4SR dataset=%s seed=%s params=%s alignment_checked=%s", name, a.seed, n_params, n_checked)
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    track = {"best_epoch": -1, "epochs_run": 0}
    _save, _train = trainer._save_checkpoint, trainer._train_epoch

    def save_ckpt(epoch, *x, **k):
        track["best_epoch"] = int(epoch)
        return _save(epoch, *x, **k)

    def train_epoch(*x, **k):
        track["epochs_run"] += 1
        return _train(*x, **k)

    trainer._save_checkpoint, trainer._train_epoch = save_ckpt, train_epoch
    _, valid = trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    test = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    ranks = None if a.no_ranks else dump_ranks(model, test_data, config["device"], out / f"{run}_test_ranks.csv")
    payload = {"model": "HM4SR", "dataset": a.dataset, "recbole_dataset": name, "seed": a.seed,
               "hidden_size": int(config["hidden_size"]), "params_trainable": n_params,
               "alignment_rows_checked": n_checked, **track,
               "valid": {k: float(v) for k, v in valid.items()}, "test": {k: float(v) for k, v in test.items()},
               "rank_check": ranks, "runtime_seconds": time.time() - t0,
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0}
    (out / f"{run}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_summary(a.summary_dir, "HM4SR" + tag, a.dataset, a.seed, payload)
    logger.info("best valid : %s", valid)
    logger.info("test result: %s", test)
    print("HM4SR_RESULT " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    sys.exit(main())
