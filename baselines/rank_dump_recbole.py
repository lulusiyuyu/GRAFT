#!/usr/bin/env python3
"""Per-user test ranks of a trained RecBole baseline checkpoint (input to the paired bootstrap).

For every test user it writes user_token, item_token and rank_at_10 (1..10, 0 = not in the
top 10) using the same scoring as RecBole's full-rank evaluator: all items scored, only the
PAD column masked, torch.topk. The metrics recomputed from the dump are printed and stored
next to it so they can be compared with the training log.

Usage (from the repository root):
  python -m baselines.rank_dump_recbole --checkpoint baselines/work/recbole/narm/microlens100k/s42/NARM-*.pth \
      --out baselines/work/ranks/narm_microlens_s42.json --rank_out baselines/work/ranks/narm_microlens_s42.csv
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch

from baselines.adapters.common import REPO_ROOT, recbole_compat_shim, resolve
from baselines.run_recbole import register


def rank_rows(scores, target, k=10):
    """1-based rank of the target inside the top-k (0 if absent), as RecBole's collector sees it."""
    topk = scores.topk(k, dim=-1).indices
    hits = topk.eq(target.unsqueeze(1))
    hit = hits.any(dim=1)
    rank0 = hits.float().argmax(dim=1)
    return torch.where(hit, rank0 + 1, torch.zeros_like(rank0))


def metrics_from_ranks(ranks):
    ranks = torch.as_tensor(ranks, dtype=torch.float64)
    out = {}
    for k in (5, 10):
        hit = (ranks > 0) & (ranks <= k)
        out[f"recall@{k}"] = float(hit.double().mean())
        out[f"ndcg@{k}"] = float(torch.where(hit, 1.0 / torch.log2(ranks + 1.0), torch.zeros_like(ranks)).mean())
        out[f"mrr@{k}"] = float(torch.where(hit, 1.0 / ranks.clamp_min(1.0), torch.zeros_like(ranks)).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSON summary")
    ap.add_argument("--rank_out", type=Path, required=True, help="CSV of per-user ranks")
    ap.add_argument("--data_path", default="dataset", help="RecBole data root (overrides the checkpoint's)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    recbole_compat_shim()
    ckpt_path = resolve(args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model_name = str(config["model"])
    register(model_name)

    from baselines.adapters.common import pick_device
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, init_seed

    device = pick_device(args.device)
    fc = config.final_config_dict
    fc["data_path"] = os.path.join(str(resolve(args.data_path)), str(config["dataset"]))
    fc["device"] = device
    fc["gpu_id"] = "" if device.type == "cpu" else fc.get("gpu_id", "0")
    fc["use_gpu"] = device.type == "cuda"
    fc["show_progress"] = False

    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train, _valid, test = data_preparation(config, dataset)
    model = get_model(model_name)(config, train._dataset).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.load_other_parameter(checkpoint.get("other_parameter"))
    model.eval()

    rows, all_ranks = [], []
    with torch.inference_mode():
        for interaction, history_index, positive_u, positive_i in test:
            interaction = interaction.to(device)
            scores = model.full_sort_predict(interaction).view(-1, dataset.item_num)
            scores[:, 0] = -torch.inf
            if history_index is not None:  # never set for sequential models
                scores[history_index] = -torch.inf
            row_index = positive_u.to(device).long()
            scores = scores[row_index]
            target = positive_i.to(device).long()
            ranks = rank_rows(scores, target).cpu()
            users = dataset.id2token(dataset.uid_field, interaction[dataset.uid_field][row_index].cpu().numpy())
            items = dataset.id2token(dataset.iid_field, target.cpu().numpy())
            rows.extend({"user_token": str(u), "item_token": str(i), "rank_at_10": int(r)}
                        for u, i, r in zip(users, items, ranks.numpy()))
            all_ranks.append(ranks)
    if not rows:
        raise RuntimeError("rank dump is empty")
    metrics = metrics_from_ranks(torch.cat(all_ranks))
    rank_out = resolve(args.rank_out)
    rank_out.parent.mkdir(parents=True, exist_ok=True)
    with rank_out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["user_token", "item_token", "rank_at_10"])
        w.writeheader()
        w.writerows(rows)
    rel = lambda p: os.path.relpath(p, REPO_ROOT)
    payload = {
        "checkpoint": rel(ckpt_path),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "model": model_name, "dataset": str(config["dataset"]), "seed": int(config["seed"]),
        "test_users": len(rows), "metrics": metrics,
        "rank_dump": rel(rank_out),
        "rank_dump_sha256": hashlib.sha256(rank_out.read_bytes()).hexdigest(),
    }
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
