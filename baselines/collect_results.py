#!/usr/bin/env python3
"""Average the per-run result files of the baselines and compare with Table 3 of the paper.

Every adapter writes baselines/work/results/<model>_<dataset>_s<seed>.json with
{"model", "dataset", "seed", "valid": {...}, "test": {"recall@10", "ndcg@10", "mrr@10", ...}}.
This script groups them by model x dataset, checks that the seeds of the paper are present,
and prints the mean test R@10 / N@10 / M@10 next to the published value.

Usage:
  python -m baselines.collect_results [--results baselines/work/results] [--model HM4SR] [--csv out.csv]
"""
import argparse
import csv
import glob
import json
import os
import statistics

from baselines.adapters.common import resolve

DATASETS = ["beauty", "toys", "games", "home", "microlens"]
METRICS = ["recall@10", "ndcg@10", "mrr@10"]

# Table 3 (tab:main) of the paper: (R@10, N@10, M@10) per dataset in DATASETS order.
PAPER = {
    "LightSANs": [(0.0857, 0.0443, 0.0316), (0.0949, 0.0487, 0.0344), (0.1254, 0.0580, 0.0375), (0.0330, 0.0169, 0.0119), (0.0895, 0.0435, 0.0295)],
    "SASRec": [(0.0821, 0.0411, 0.0285), (0.0880, 0.0439, 0.0302), (0.1085, 0.0532, 0.0365), (0.0303, 0.0153, 0.0107), (0.0842, 0.0405, 0.0272)],
    "NARM": [(0.0638, 0.0371, 0.0290), (0.0560, 0.0342, 0.0275), (0.1015, 0.0539, 0.0396), (0.0158, 0.0091, 0.0071), (0.0776, 0.0430, 0.0325)],
    "GRU4Rec": [(0.0591, 0.0341, 0.0266), (0.0534, 0.0312, 0.0244), (0.0997, 0.0519, 0.0374), (0.0160, 0.0091, 0.0070), (0.0765, 0.0418, 0.0313)],
    "BERT4Rec": [(0.0377, 0.0194, 0.0139), (0.0304, 0.0163, 0.0120), (0.0707, 0.0349, 0.0241), (0.0097, 0.0047, 0.0032), (0.0509, 0.0262, 0.0187)],
    "TedRec": [(0.0787, 0.0446, 0.0343), (0.0792, 0.0448, 0.0343), (0.1210, 0.0640, 0.0468), (0.0247, 0.0137, 0.0104), (0.0892, 0.0444, 0.0309)],
    "UniSRec": [(0.0852, 0.0417, 0.0284), (0.0889, 0.0422, 0.0278), (0.1250, 0.0563, 0.0354), (0.0303, 0.0148, 0.0101), (0.0858, 0.0408, 0.0271)],
    "MCD4SR": [(0.0826, 0.0470, 0.0362), (0.0917, 0.0518, 0.0396), (0.1217, 0.0637, 0.0462), (0.0296, 0.0165, 0.0125), (0.0823, 0.0456, 0.0344)],
    "HM4SR": [(0.0792, 0.0488, 0.0395), (0.0862, 0.0562, 0.0470), (0.1221, 0.0679, 0.0514), (0.0277, 0.0182, 0.0153), (0.0780, 0.0427, 0.0320)],
    "ATHWE": [(0.0804, 0.0482, 0.0383), (0.0887, 0.0550, 0.0447), (0.1247, 0.0688, 0.0519), (0.0293, 0.0182, 0.0149), (0.0859, 0.0468, 0.0349)],
    "TMMSRec": [(0.0838, 0.0427, 0.0301), (0.0945, 0.0475, 0.0331), (0.1281, 0.0602, 0.0396), (0.0291, 0.0143, 0.0097), (0.0796, 0.0414, 0.0297)],
    "SGP4SR": [(0.0954, 0.0512, 0.0378), (0.1127, 0.0597, 0.0436), (0.1140, 0.0570, 0.0399), (0.0391, 0.0218, 0.0166), (0.0817, 0.0423, 0.0303)],
    "DMMD4SR": [(0.0831, 0.0414, 0.0286), (0.0896, 0.0439, 0.0296), (0.1127, 0.0544, 0.0367), (0.0297, 0.0149, 0.0104), (0.0837, 0.0402, 0.0269)],
    "WEARec": [(0.0813, 0.0390, 0.0261), (0.0887, 0.0420, 0.0277), (0.1168, 0.0571, 0.0390), (0.0298, 0.0145, 0.0098), (0.0912, 0.0440, 0.0296)],
    "MQSA-TED": [(0.0836, 0.0414, 0.0284), (0.0904, 0.0443, 0.0300), (0.1180, 0.0582, 0.0401), (0.0305, 0.0148, 0.0099), (0.0920, 0.0448, 0.0304)],
    "LLM-ESR": [(0.0741, 0.0379, 0.0270), (0.0763, 0.0384, 0.0269), (0.1153, 0.0578, 0.0405), (0.0263, 0.0135, 0.0097), (0.0877, 0.0464, 0.0338)],
}

# Seeds behind each Table 3 entry (Appendix, tab:seeds).
def paper_seeds(model, dataset):
    if model == "WEARec":
        return [42, 43, 44, 45]
    if model in ("SGP4SR", "HM4SR", "MCD4SR", "DMMD4SR", "ATHWE", "TMMSRec", "LLM-ESR"):
        return [42, 43, 44]
    # classic ID-only, MQSA-TED, UniSRec, TedRec: one seed on Amazon, three on MicroLens
    return [42, 43, 44] if dataset == "microlens" else [42]


ALIASES = {"MQSA_TED": "MQSA-TED", "LLM_ESR": "LLM-ESR", "LLMESR": "LLM-ESR"}


def load(results_dir):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as fh:
            r = json.load(fh)
        model = ALIASES.get(r["model"], r["model"])
        runs.setdefault((model, r["dataset"]), {})[int(r["seed"])] = r
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="baselines/work/results")
    ap.add_argument("--model", default=None, help="only this model (paper name, e.g. MQSA-TED)")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    runs = load(str(resolve(a.results)))
    rows = []
    print(f"{'model':10s} {'dataset':9s} seeds      " + "  ".join(f"{m:>17s}" for m in ("R@10 ours/paper", "N@10 ours/paper", "M@10 ours/paper")))
    for model in PAPER:
        if a.model and model != a.model:
            continue
        for j, ds in enumerate(DATASETS):
            got = runs.get((model, ds), {})
            want = paper_seeds(model, ds)
            have = [s for s in want if s in got]
            if not have:
                continue
            means = [statistics.mean(float(got[s]["test"][m]) for s in have) for m in METRICS]
            flag = "" if len(have) == len(want) else f"  (missing seeds {sorted(set(want) - set(have))})"
            cells = "  ".join(f"{means[k]:.4f}/{PAPER[model][j][k]:.4f}" for k in range(3))
            print(f"{model:10s} {ds:9s} {','.join(map(str, have)):10s} {cells}{flag}")
            rows.append({"model": model, "dataset": ds, "seeds": " ".join(map(str, have)),
                         **{f"{m}_mean": means[k] for k, m in enumerate(METRICS)},
                         **{f"{m}_paper": PAPER[model][j][k] for k, m in enumerate(METRICS)}})
    if a.csv:
        with open(resolve(a.csv), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["model"])
            w.writeheader()
            w.writerows(rows)
    if not rows:
        print("no result files found")


if __name__ == "__main__":
    main()
