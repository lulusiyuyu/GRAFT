"""ATHWE (lulusiyuyu/ATHWE @63e747e, official code) under the paper's protocol.

Protocol (shared by every baseline):
  * the shared pre-split atomic files, read through the copy with a timestamp_list column
    written by `python -m baselines.adapters.time_atomic.build` (rows asserted identical);
    full-catalogue leave-one-out evaluation, no history masking, MAX_ITEM_LIST_LENGTH 50;
  * d = 64 and batch size 1024 (both also the official defaults);
  * text / image features: channels 0 / 1 of the shared frozen 256-d table, re-indexed to
    this run's RecBole internal ids and checked against dataset/<name>/vlm_emb_recbole.npy;
    category multi-hot for ATHWE's attribute loss: the top-100 Amazon categories /
    MicroLens tags (baselines/adapters/hm4sr/categories.py), re-indexed the same way;
  * validation NDCG@10 selects the checkpoint and stops training; test is reported once.

Changes, all in this wrapper (the official files are used unmodified):
  1. the official text/image projections are nn.Linear(768, d); our features are 256-d,
     so the input width is taken from the feature table (created, as upstream, after
     apply(_init_weights), i.e. with PyTorch's default init);
  2. the history is right-padded to MAX_ITEM_LIST_LENGTH = 50 before the forward pass, as
     RecBole's native augmentation (the official data path) does; the wavelet module
     (db4, J=4) needs an even width and our pre-split files are 47-49 wide;
  3. numpy-2 aliases are restored before the bundled RecBole fork loads.
Official hyperparameters otherwise (config/data.yaml + config/Home_and_Kitchen.yaml, the
only dataset config shipped); `epochs` is raised from 20 to 200 so that validation early
stopping (official patience 30) decides when to stop. See configs/baselines/athwe_*.yaml.

Outputs in <work_dir>/results/: <dataset>_s<seed>.json and <dataset>_s<seed>_test_ranks.csv
(0-based strict-greater full-catalogue rank; equals the RecBole metrics).
Needs a GPU (the upstream code places tensors on 'cuda'); pick it with CUDA_VISIBLE_DEVICES.

  python -m baselines.adapters.athwe.run_athwe --config configs/baselines/athwe_beauty.yaml --seed 42
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import numpy as np

from baselines.adapters.common import config_parser, parse_with_config, processed_name, recbole_name, resolve
from baselines.adapters.hm4sr import categories
from baselines.adapters.hm4sr.train import write_summary
from baselines.adapters.hm4sr.upstream import checkpoint_encoders, gpu_config, use_fork

# Fixed protocol settings passed to RecBole on top of the two official config files.
PROTOCOL = {
    "show_progress": False,
    "benchmark_filename": ["train", "valid", "test"],
    "load_col": {"inter": ["user_id", "item_id_list", "timestamp_list", "item_id", "timestamp"]},
    "alias_of_item_id": ["item_id_list"],
    "USER_ID_FIELD": "user_id", "ITEM_ID_FIELD": "item_id", "TIME_FIELD": "timestamp",
    "user_inter_num_interval": "[0,inf)", "item_inter_num_interval": "[0,inf)",
    "val_interval": None, "unused_col": None,
    "eval_args": {"split": None, "order": "TO", "mode": "full", "group_by": None},
    "metrics": ["Recall", "NDCG", "MRR"], "topk": [5, 10, 20], "valid_metric": "NDCG@10",
    "metric_decimal_place": 6,
}


def parse(argv=None):
    ap = config_parser(__doc__)
    ap.add_argument("--dataset", required=True, choices=["beauty", "toys", "games", "home", "microlens"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--official_configs", nargs="+", default=["config/data.yaml", "config/Home_and_Kitchen.yaml"],
                    help="config files of the ATHWE checkout, in order")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--stopping_step", type=int, default=30)
    ap.add_argument("--train_batch_size", type=int, default=1024)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--topc", type=int, default=100, help="category / tag vocabulary size")
    ap.add_argument("--override", type=json.loads, default={}, help="JSON dict of extra RecBole settings")
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--time_atomic_root", default="baselines/work/time_atomic")
    ap.add_argument("--item_feature", default="data/raw/microlens1m/item_feature.parquet",
                    help="MicroLens only: official MicroLens-1M item_feature.parquet (tags)")
    ap.add_argument("--work_dir", default="baselines/work/athwe")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="activation checkpointing of the three Transformer encoders (memory only)")
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--no_ranks", action="store_true")
    ap.add_argument("--summary_dir", default="baselines/work/results",
                    help="also write the uniform athwe_<dataset>_s<seed>.json summary here")
    ap.add_argument("--legacy_category_table", default=None,
                    help="reproduce the logged Amazon runs exactly: path to an HM4SR-prepared cat.pt "
                         "(HM4SR internal-id order) that is read as if it were in our item-id order; "
                         "see the README. Default: the correctly aligned table.")
    return parse_with_config(ap, argv)


def category_table_our_order(a, n_items):
    proc = resolve(a.processed_root) / processed_name(a.dataset)
    if a.legacy_category_table:
        import torch
        table = torch.load(resolve(a.legacy_category_table), weights_only=False).float().numpy()
        assert table.shape[0] == n_items + 1, table.shape
        return table
    if a.dataset == "microlens":
        item2id = json.loads((proc / "id_maps.json").read_text())["item2id"]
        return categories.microlens_tags(resolve(a.item_feature), item2id, n_items, a.topc)
    return categories.amazon_categories(proc / "item_meta.parquet", n_items, a.topc)


def build_features(a, dataset, out_dir):
    """txt/img/cat tables in THIS run's RecBole internal-id order (row 0 = padding)."""
    import torch

    tok = list(dataset.field2id_token[dataset.iid_field])
    n = len(tok)
    vlm = np.load(resolve(a.processed_root) / processed_name(a.dataset) / "vlm_emb.npy")
    assert vlm.shape[0] == n and vlm.shape[1] >= 2, (vlm.shape, n)
    vlm32 = vlm.astype(np.float32)
    txt = categories.reindex_rows(vlm32[:, 0], tok)
    img = categories.reindex_rows(vlm32[:, 1], tok)
    shared = np.load(resolve(a.data_root) / recbole_name(a.dataset) / "vlm_emb_recbole.npy")
    assert shared.shape[0] == n and np.allclose(shared[:, 0], txt, atol=1e-6) \
        and np.allclose(shared[:, 1], img, atol=1e-6), "re-indexed features differ from vlm_emb_recbole.npy"
    cat = categories.reindex_rows(category_table_our_order(a, n - 1), tok)
    for name, arr in (("txt_emb.pt", txt), ("img_emb.pt", img), ("cat.pt", cat)):
        tmp = out_dir / f".{name}.{os.getpid()}"
        torch.save(torch.from_numpy(np.ascontiguousarray(arr)), tmp)
        os.replace(tmp, out_dir / name)
    return {"items_with_category": int((cat.sum(1) > 0).sum()), "n_items": n - 1, "feat_dim": int(txt.shape[1])}


def dump_ranks(model, test_data, device, path):
    """Per-user test rank (strict-greater count over the full catalogue; pad excluded)."""
    import torch

    model.eval()
    ds = test_data._dataset
    rows = []
    with torch.no_grad():
        for interaction, _h, positive_u, positive_i in test_data:
            interaction = interaction.to(device)
            scores = model.full_sort_predict(interaction).view(-1, ds.item_num)
            scores[:, 0] = -float("inf")
            pos_u, pos_i = positive_u.to(device), positive_i.to(device)
            tgt = scores[pos_u, pos_i]
            rank = (scores[pos_u] > tgt.unsqueeze(1)).sum(1)
            users = ds.id2token(ds.uid_field, interaction[ds.uid_field][pos_u].cpu().numpy())
            items = ds.id2token(ds.iid_field, pos_i.cpu().numpy())
            rows.extend(zip(users, items, rank.cpu().numpy().tolist()))
    with open(path, "w") as f:
        f.write("user_token,item_token,rank\n")
        for u, i, r in rows:
            f.write(f"{u},{i},{r}\n")
    r = np.array([x[2] for x in rows])
    return {"n": len(r), "ndcg@10": float(np.where(r < 10, 1 / np.log2(r + 2), 0).mean()),
            "recall@10": float((r < 10).mean()), "mrr@10": float(np.where(r < 10, 1 / (r + 1), 0).mean())}


def make_model_class(athwe_mod, grad_ckpt):
    import torch.nn.functional as F
    from torch import nn

    class ATHWEOurs(athwe_mod.ATHWE):
        """Official ATHWE; only the adaptations listed in the module docstring."""

        def __init__(self, config, dataset):
            super().__init__(config, dataset)
            feat_dim = int(self.txt_embedding.weight.shape[1])
            if self.txt_projection.in_features != feat_dim:
                self.txt_projection = nn.Linear(feat_dim, self.hidden_size)
                self.img_projection = nn.Linear(feat_dim, self.hidden_size)
            if grad_ckpt:
                checkpoint_encoders((self.item_seq, self.txt_seq, self.img_seq))

        def _pad(self, interaction):
            seq = interaction[self.ITEM_SEQ]
            gap = self.max_seq_length - seq.shape[1]
            if gap > 0:
                interaction[self.ITEM_SEQ] = F.pad(seq, (0, gap))
                if "timestamp_list" in interaction.interaction:
                    interaction["timestamp_list"] = F.pad(interaction["timestamp_list"], (0, gap))
            return interaction

        def calculate_loss(self, interaction):
            return super().calculate_loss(self._pad(interaction))

        def predict(self, interaction):
            return super().predict(self._pad(interaction))

        def full_sort_predict(self, interaction):
            return super().full_sort_predict(self._pad(interaction))

    return ATHWEOurs


def stage_atomic_files(a, work):
    name = recbole_name(a.dataset)
    src = resolve(a.time_atomic_root) / name
    dst = work / "dataset" / name
    dst.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        f = src / f"{name}.{split}.inter"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing; run `python -m baselines.adapters.time_atomic.build` first")
        shutil.copyfile(f, dst / f.name)
    return dst


def main(argv=None):
    a = parse(argv)
    name = recbole_name(a.dataset)
    work = resolve(a.work_dir)
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    data_dir = stage_atomic_files(a, work)
    root = use_fork("ATHWE")
    official = [str(root / c) for c in a.official_configs]
    os.chdir(work)  # ATHWE loads ./dataset/<name>/{txt_emb,img_emb,cat}.pt relative to cwd

    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_trainer, init_logger, init_seed
    import recbole_model.ATHWE as athwe_mod

    ATHWEOurs = make_model_class(athwe_mod, a.grad_ckpt)
    run = f"{a.dataset}_s{a.seed}"
    t0 = time.time()
    config_dict = {**PROTOCOL, "seed": a.seed, **gpu_config(None), "data_path": str(work / "dataset") + "/",
                   "epochs": a.epochs, "stopping_step": a.stopping_step,
                   "train_batch_size": a.train_batch_size, "eval_batch_size": a.eval_batch_size,
                   "hidden_size": a.hidden_size, "checkpoint_dir": str(work / "saved" / run)}
    config_dict.update(a.override)
    sys.argv = sys.argv[:1]  # RecBole would otherwise parse our --key=value flags as config
    config = Config(model=ATHWEOurs, dataset=name, config_file_list=official, config_dict=config_dict)
    if a.mem_frac and config["device"].type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    feat_info = build_features(a, dataset, data_dir)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = ATHWEOurs(config, train_data._dataset).to(config["device"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[athwe] {run} params={n_params} feat={feat_info}", flush=True)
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
    _score, best_valid = trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    test = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    ranks = None if a.no_ranks else dump_ranks(model, test_data, config["device"], out / f"{run}_test_ranks.csv")
    payload = {"model": "ATHWE", "dataset": a.dataset, "recbole_dataset": name, "seed": a.seed,
               "overrides": a.override, "legacy_category_table": bool(a.legacy_category_table),
               "hidden_size": int(config["hidden_size"]), "train_batch_size": int(config["train_batch_size"]),
               "learning_rate": float(config["learning_rate"]), "epochs_cap": a.epochs,
               "stopping_step": a.stopping_step, **track, "params_trainable": n_params, "feat_info": feat_info,
               "valid": {k: float(v) for k, v in best_valid.items()},
               "test": {k: float(v) for k, v in test.items()}, "rank_check": ranks,
               "runtime_seconds": time.time() - t0,
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0}
    (out / f"{run}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_summary(a.summary_dir, "ATHWE", a.dataset, a.seed, payload)
    print("ATHWE_RESULT " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
