# -*- coding: utf-8 -*-
"""Collect the test (and best-validation) metrics from run logs and print per-run rows and seed means.

    python scripts/reproduce/summarize.py runs/main
    python scripts/reproduce/summarize.py runs/ablation --csv runs/ablation/summary.csv

Log names are those written by run_main.sh / run_ablation.sh: ``<ds>_s<seed>.log`` or
``<variant>__<ds>_s<seed>.log``. A run counts only if its log has a ``test result`` line.
"""
import argparse
import ast
import csv
import glob
import os
import re
import statistics
import sys

_TEST = re.compile(r"test result: OrderedDict\((\[.*?\])\)")
_VALID = re.compile(r"best valid : OrderedDict\((\[.*?\])\)")
_NAME = re.compile(r"^(?:(?P<variant>.+?)__)?(?P<ds>.+)_s(?P<seed>\d+)$")


def _parse(pattern, text):
    found = pattern.findall(text)
    if not found:
        return None
    pairs = ast.literal_eval(found[-1].replace("np.float64(", "("))
    return {k: float(v) for k, v in pairs}


def parse_log(path):
    with open(path, errors="replace") as f:
        text = f.read()
    return _parse(_TEST, text), _parse(_VALID, text)


def collect(run_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.log"))):
        stem = os.path.basename(path)[:-4]
        m = _NAME.match(stem)
        if not m:
            continue
        test, valid = parse_log(path)
        if test is None:
            continue
        rows.append({"variant": m.group("variant") or "full", "dataset": m.group("ds"),
                     "seed": int(m.group("seed")), "test": test, "valid": valid or {}})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--metrics", nargs="+", default=["recall@10", "ndcg@10", "mrr@10"])
    p.add_argument("--csv", default=None, help="also write the per-run rows here")
    args = p.parse_args(argv)

    rows = collect(args.run_dir)
    if not rows:
        print(f"no finished runs under {args.run_dir}")
        return 1
    ms = args.metrics
    print("variant\tdataset\tseed\t" + "\t".join(f"test {m}" for m in ms) + "\tvalid ndcg@10")
    for r in rows:
        vals = "\t".join(f"{r['test'].get(m, float('nan')):.4f}" for m in ms)
        print(f"{r['variant']}\t{r['dataset']}\t{r['seed']}\t{vals}\t{r['valid'].get('ndcg@10', float('nan')):.4f}")
    print("\nseed means")
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["dataset"]), []).append(r)
    for (variant, ds), rs in groups.items():
        means = []
        for m in ms:
            xs = [r["test"][m] for r in rs if m in r["test"]]
            means.append(f"{statistics.mean(xs):.4f}" if xs else "n/a")
        seeds = ",".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))
        print(f"{variant}\t{ds}\tseeds {seeds}\t" + " / ".join(means))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "dataset", "seed"] + [f"test_{m}" for m in ms] + ["valid_ndcg@10"])
            for r in rows:
                w.writerow([r["variant"], r["dataset"], r["seed"]] + [r["test"].get(m) for m in ms]
                           + [r["valid"].get("ndcg@10")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
