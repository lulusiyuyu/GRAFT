"""Re-evaluate a trained MCD4SR checkpoint with and without history masking, and dump
per-user test ranks (for the paired bootstrap). CPU is fine.

Writes <work_dir>/results/<ds>_s<seed>_mask_effect.json (valid and test, both ways) and
<work_dir>/rank_dumps/<ds>_mcd4sr_s<seed>_{unmasked,masked}_ranks.csv with columns
user_token, item_token, rank_at_10 (1..10, 0 = not in top 10), rank_at_50.
The unmasked numbers are the paper's protocol (Table 3); the masked ones are disclosed.

  python -m baselines.adapters.mcd4sr.evaluate --config configs/baselines/mcd4sr_beauty.yaml --seed 42
"""
import csv
import json
from pathlib import Path

import numpy as np

from baselines.adapters.common import config_parser, parse_with_config, pick_device, recbole_name, resolve
from baselines.adapters.mcd4sr.train import add_train_args, evaluate, load_setup, make_loader, read_split


def ranks_to_metrics(rank_at_10):
    """R/N/M@10 from 1-based ranks (0 = outside the top 10)."""
    rk = np.asarray(rank_at_10)
    h = rk > 0
    return {"recall@10": float(h.mean()), "ndcg@10": float(np.where(h, 1 / np.log2(rk + 1.0), 0).mean()),
            "mrr@10": float(np.where(h, 1 / np.maximum(rk, 1), 0).mean())}


def topk_rank(topk_idx, target):
    """1-based position of target in topk_idx rows (0 if absent)."""
    import torch

    hit = topk_idx.eq(target.unsqueeze(1))
    return torch.where(hit.any(1), hit.float().argmax(1).add(1), torch.zeros_like(target))


def main(argv=None):
    ap = add_train_args(config_parser(__doc__))
    ap.add_argument("--ckpt", default=None, help="default: <work_dir>/checkpoints/<ds>_s<seed>/best_model.pt")
    ap.add_argument("--no_ranks", action="store_true")
    a = parse_with_config(ap, argv)
    import torch
    from baselines.adapters.mcd4sr.model import build_model

    dev = pick_device(a.device)
    config, n = load_setup(a)
    rb = recbole_name(a.dataset)
    run_id = f"{rb}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    work = resolve(a.work_dir)
    ckpt = Path(a.ckpt) if a.ckpt else work / "checkpoints" / run_id / "best_model.pt"
    state = torch.load(resolve(ckpt), map_location=dev, weights_only=False)["model"]
    out = {"dataset": rb, "seed": a.seed}
    loaders = {s: make_loader(config, read_split(a.data_root, a.dataset, s), n, a.eval_batch_size, False)
               for s in ("valid", "test")}
    for name, masked in (("history_masked", True), ("no_history_mask", False)):
        model = build_model(config, mask_history=masked).to(dev)
        model.load_state_dict(state)
        for split, loader in loaders.items():
            out.setdefault(name, {})[split] = evaluate(model, loader, dev, config)
            print(name, split, {k: round(v, 6) for k, v in out[name][split].items() if k.endswith("@10")}, flush=True)
        if a.no_ranks:
            continue
        rows = []
        model.eval()
        with torch.no_grad():
            for batch in loaders["test"]:
                batch = type(batch)(*(v.to(dev) for v in batch))
                r50 = topk_rank(model.calculate_loss(batch=batch, device=dev, args=config, epoch=-1).topk_idx[:, :50],
                                batch.target)
                r10 = torch.where(r50 <= 10, r50, torch.zeros_like(r50))
                rows += [(str(u), str(t), int(v), int(v50)) for u, t, v, v50 in
                         zip(batch.user_ids.tolist(), batch.target.add(1).tolist(), r10.tolist(), r50.tolist())]
        met = ranks_to_metrics([r[2] for r in rows])
        for k, v in met.items():
            assert abs(v - out[name]["test"][k]) < 1e-6, (name, k, v, out[name]["test"][k])
        tag = "masked" if masked else "unmasked"
        p = work / "rank_dumps" / f"{rb}_mcd4sr_s{a.seed}_{tag}_ranks.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_token", "item_token", "rank_at_10", "rank_at_50"])
            w.writerows(rows)
        out[name]["rank_dump"] = str(p.relative_to(work))
    res = work / "results" / f"{run_id}_mask_effect.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", res)


if __name__ == "__main__":
    main()
