"""Train MCD4SR under the GRAFT protocol (d=64, full-catalogue ranking, shared features).

Data: the shared pre-split atomic files dataset/<ds>/<ds>.{train,valid,test}.inter, read
directly (item token - 1 = MCD4SR's zero-based item index); features from
prepare_features.py, checked before training on 500 probe items against
data/processed/<ds>/vlm_emb.npy. Optimiser, learning rates, loss weights and the other
hyperparameters are the upstream defaults (see model.model_config), with width 64,
batch 1024, gradient clipping 1.0, and validation NDCG@10 early stopping (patience 10).

Evaluation. The test split is evaluated once, with the best-validation checkpoint, both
without (`test`, the paper's protocol and the main-table number) and with
(`test_history_masked`) masking of the user's history items. `select_mask_history`
controls the validation metric used for early stopping; the paper's runs selected on the
history-masked validation NDCG@10 (an artefact of our first adapter), which the paper
configs keep so that the checkpoints are reproduced; set it to false for a fully
unmasked protocol.

  CUDA_VISIBLE_DEVICES=<gpu> python -m baselines.adapters.mcd4sr.train \
      --config configs/baselines/mcd4sr_beauty.yaml --seed 42
"""
import csv
import json
import random
import time

import numpy as np

from baselines.adapters.summary import write_summary
from baselines.adapters.common import (DATASETS, config_parser, limit_gpu_memory, parse_with_config, pick_device,
                                       processed_name, recbole_name, resolve)

UPSTREAM_COMMIT = "28b380e70b00b8283f4390e95a96daa46a84eaf1"


def str2bool(s):
    return str(s).lower() in ("1", "true", "yes")


def add_train_args(ap):
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="seeds used for the paper (informational)")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--work_dir", default="baselines/work/mcd4sr")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--stopping_step", type=int, default=10)
    ap.add_argument("--select_mask_history", type=str2bool, default=False,
                    help="early stopping on history-masked validation NDCG@10 (the paper's runs: true)")
    ap.add_argument("--max_train_batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max_eval_batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summary_dir", default="baselines/work/results",
                    help="uniform per-run summary for baselines/collect_results.py (not written for smoke runs)")
    return ap


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_split(data_root, dataset, split):
    """[(user, history (0-based items), target (0-based), len)] from one atomic file."""
    rb = recbole_name(dataset)
    path = resolve(data_root) / rb / f"{rb}.{split}.inter"
    samples = []
    with open(path) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            history = [int(item) - 1 for item in row["item_id_list:token_seq"].split()]
            samples.append((int(row["user_id:token"]), history, int(row["item_id:token"]) - 1, len(history)))
    return samples


def feature_dir(work_dir, dataset):
    return resolve(work_dir) / "features" / recbole_name(dataset)


def load_setup(a):
    """(config, num_items) for the features of this dataset."""
    from baselines.adapters.mcd4sr.model import model_config

    fd = feature_dir(a.work_dir, a.dataset)
    num_items = json.loads((fd / "ADAPTATION_MANIFEST.json").read_text())["num_items"]
    return model_config(fd / "text_feat.pt", fd / "image_feat.pt", num_items, a.hidden_size), num_items


def check_alignment(config, processed_dir, num_items, n_probe=500):
    """The row MCD4SR reads for item i (row i-1) must be item i's shared feature."""
    import torch

    source_bank = np.load(processed_dir / "vlm_emb.npy", mmap_mode="r")
    text_bank = torch.load(config.text_feat_path)
    image_bank = torch.load(config.image_feat_path)
    probe = np.random.default_rng(0).choice(np.arange(1, num_items + 1), size=min(n_probe, num_items), replace=False)
    if not (np.allclose(text_bank[probe - 1].numpy(), source_bank[probe, 0], atol=1e-6)
            and np.allclose(image_bank[probe - 1].numpy(), source_bank[probe, 1], atol=1e-6)):
        raise RuntimeError("MCD4SR feature rows are not aligned with item tokens")


def make_loader(config, samples, num_items, batch_size, train, seed=None):
    import torch
    from torch.utils.data import DataLoader
    from data.processed import SeqData            # upstream, on sys.path via model.py
    from utils.collate_fn import collate_seqbatch  # upstream

    ds = SeqData(config, samples, num_items=num_items, is_train=train)
    if train:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
                          collate_fn=collate_seqbatch, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_seqbatch, num_workers=0)


def evaluate(model, loader, device, config, max_batches=None):
    import torch
    from metrics import MetricsAccumulator         # upstream evaluate/metrics.py

    model.eval()
    acc = MetricsAccumulator()
    acc.reset()
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            batch = type(batch)(*(value.to(device) for value in batch))
            output = model.calculate_loss(batch=batch, device=device, args=config, epoch=-1)
            acc.accumulate(batch.target.unsqueeze(1), output.topk_idx)
    result = acc.get_results(ks=[5, 10, 20, 50])
    return {key: value for key, value in result.items() if key != "curve"}


def main(argv=None):
    ap = add_train_args(config_parser(__doc__))
    a = parse_with_config(ap, argv)
    import torch
    from baselines.adapters.mcd4sr.model import build_model
    from utils.optimizer import build_optimizer  # upstream

    device = pick_device(a.device)
    limit_gpu_memory(a.mem_frac, device)
    seed_everything(a.seed)
    config, num_items = load_setup(a)

    splits = {name: read_split(a.data_root, a.dataset, name) for name in ("train", "valid", "test")}
    for name, samples in splits.items():
        if any(not s[1] for s in samples):
            raise RuntimeError(f"empty history in {a.dataset} {name}")
        if any(s[2] < 0 or s[2] >= num_items for s in samples):
            raise RuntimeError(f"item range mismatch in {a.dataset} {name}")
    loaders = {"train": make_loader(config, splits["train"], num_items, a.batch_size, True, a.seed),
               "valid": make_loader(config, splits["valid"], num_items, a.eval_batch_size, False),
               "test": make_loader(config, splits["test"], num_items, a.eval_batch_size, False)}
    check_alignment(config, resolve(a.processed_root) / processed_name(a.dataset), num_items)

    model = build_model(config, mask_history=a.select_mask_history).to(device)
    optimizer = build_optimizer(model, weight_decay=config.weight_decay, lr_id_encoder=1e-4, lr_modal_encoder=1e-4,
                                lr_denoiser=1e-4, lr_item=1e-3, lr_modal_proj=1e-3, lr_default=1e-3)
    run_id = f"{recbole_name(a.dataset)}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    ckpt_dir = resolve(a.work_dir) / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ckpt_dir / "best_model.pt"
    started = time.time()
    best_score, best_epoch, best_valid, stale = -1.0, -1, None, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(a.epochs):
        model.train()
        loss_sum, batches, t_ep = 0.0, 0, time.time()
        for index, batch in enumerate(loaders["train"]):
            if a.max_train_batches is not None and index >= a.max_train_batches:
                break
            batch = type(batch)(*(value.to(device) for value in batch))
            optimizer.zero_grad(set_to_none=True)
            loss = model.calculate_loss(batch=batch, device=device, args=config, epoch=epoch).loss["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch={epoch} batch={index}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        valid = evaluate(model, loaders["valid"], device, config, a.max_eval_batches)
        score = valid["ndcg@10"]
        print(f"epoch={epoch} loss={loss_sum / max(batches, 1):.6f} valid_ndcg10={score:.6f} "
              f"valid_recall10={valid['recall@10']:.6f} seconds={time.time() - t_ep:.2f}", flush=True)
        if score > best_score:
            best_score, best_epoch, best_valid, stale = score, epoch, valid, 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
        else:
            stale += 1
            if stale >= a.stopping_step:
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model"])
    tests = {}
    for masked in (False, True):
        model.mask_history = masked
        tests[masked] = evaluate(model, loaders["test"], device, config, a.max_eval_batches)
    payload = {"status": "ok", "model": "MCD4SR", "source_commit": UPSTREAM_COMMIT, "dataset": recbole_name(a.dataset),
               "seed": a.seed, "hidden_size": a.hidden_size, "batch_size": a.batch_size,
               "eval_batch_size": a.eval_batch_size, "epochs_cap": a.epochs, "stopping_step": a.stopping_step,
               "select_mask_history": a.select_mask_history, "feature_alignment": "verified_our_item_id_order",
               "num_items": num_items, "split_sizes": {k: len(v) for k, v in splits.items()},
               "params_total": sum(p.numel() for p in model.parameters()),
               "best_epoch": best_epoch, "valid": best_valid,
               "test": tests[False], "test_history_masked": tests[True],
               "runtime_seconds": time.time() - started,
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
               "checkpoint": str(checkpoint.relative_to(resolve(a.work_dir))),
               "smoke": a.max_train_batches is not None or a.max_eval_batches is not None}
    out = resolve(a.work_dir) / "results" / f"{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("MCD4SR_RESULT " + json.dumps(payload, sort_keys=True), flush=True)
    if not payload["smoke"]:
        write_summary("MCD4SR", a.dataset, a.seed, best_valid, tests[False], a.summary_dir,
                      test_history_masked=tests[True], select_mask_history=a.select_mask_history,
                      best_epoch=best_epoch)
    return payload


if __name__ == "__main__":
    main()
