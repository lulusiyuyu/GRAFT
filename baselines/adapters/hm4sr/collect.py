"""Collect the per-seed results of train.py (HM4SR) or run_athwe.py (ATHWE) into a
Table 3 row, and write the per-user ranks in the paired-bootstrap format.

For every <dataset>_s<seed>.json in --results_dir it
  * recomputes R/N/M@10 from <dataset>_s<seed>_test_ranks.csv and checks them against
    the RecBole test metrics in the JSON (|diff| < 1e-5);
  * writes rank_dumps/<dataset>_<label>_s<seed>_ranks.csv with columns
    user_token,item_token,rank_at_10 (1..10, 0 = outside the top 10),rank_full (1-based);
and writes summary.csv: mean and sample standard deviation over seeds of test
R@10 / N@10 / M@10 per dataset.

  python -m baselines.adapters.hm4sr.collect --results_dir baselines/work/hm4sr/results --label hm4sr
  python -m baselines.adapters.hm4sr.collect --results_dir baselines/work/athwe/results --label athwe
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics

import numpy as np

from baselines.adapters.common import resolve

MET = ("recall@10", "ndcg@10", "mrr@10")


def metrics_from_ranks(r: np.ndarray) -> dict:
    """0-based ranks -> Recall/NDCG/MRR@10 (one relevant item per user)."""
    r = np.asarray(r)
    return {"recall@10": float((r < 10).mean()),
            "ndcg@10": float(np.where(r < 10, 1 / np.log2(r + 2), 0).mean()),
            "mrr@10": float(np.where(r < 10, 1 / (r + 1), 0).mean())}


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--label", required=True, help="model label used in the rank-dump file names")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args(argv)
    src = resolve(a.results_dir)
    dumps = src / "rank_dumps"
    dumps.mkdir(exist_ok=True)
    per_ds = {}
    for js in sorted(src.glob("*_s[0-9]*.json")):
        m = re.fullmatch(r"(.+)_s(\d+)", js.stem)
        if not m or int(m.group(2)) not in a.seeds:
            continue
        ds, seed = m.group(1), int(m.group(2))
        ref = json.loads(js.read_text())["test"]
        rank_csv = src / f"{js.stem}_test_ranks.csv"
        if rank_csv.exists():
            rows = list(csv.DictReader(open(rank_csv)))
            r = np.array([int(x["rank"]) for x in rows])
            for k, v in metrics_from_ranks(r).items():
                assert abs(v - ref[k]) < 1e-5, (js.name, k, v, ref[k])
            with open(dumps / f"{ds}_{a.label}_s{seed}_ranks.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["user_token", "item_token", "rank_at_10", "rank_full"])
                for x, rr in zip(rows, r):
                    w.writerow([x["user_token"], x["item_token"], int(rr) + 1 if rr < 10 else 0, int(rr) + 1])
        per_ds.setdefault(ds, {})[seed] = ref
    with open(src / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n_seeds", "seeds"] + [f"{k}_{s}" for k in MET for s in ("mean", "std")])
        for ds, by_seed in sorted(per_ds.items()):
            seeds = sorted(by_seed)
            cells = []
            for k in MET:
                cells += list(mean_std([by_seed[s][k] for s in seeds]))
            w.writerow([ds, len(seeds), " ".join(map(str, seeds))] + [f"{c:.6f}" for c in cells])
            print(ds, seeds, " ".join(f"{k}={c:.4f}" for k, c in zip(MET, cells[::2])))


if __name__ == "__main__":
    main()
