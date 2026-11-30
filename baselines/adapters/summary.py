"""Uniform per-run summary written by the standalone baseline adapters (MCD4SR, TMMSRec,
LLM-ESR) and read by baselines/collect_results.py:

  <summary_dir>/<key>_<short>_s<seed>.json
  {"model": ..., "dataset": <beauty|toys|games|home|microlens>, "seed": int,
   "valid": {"ndcg@10": ...}, "test": {"recall@10": ..., "ndcg@10": ..., "mrr@10": ...}, ...}
"""
import json

from baselines.adapters.common import DATASETS, resolve

SHORT = {"beauty": "beauty", "toys2014": "toys", "games2014": "games", "home2014": "home",
         "microlens100k": "microlens"}
KEY = {"MCD4SR": "mcd4sr", "TMMSRec": "tmmsrec", "LLM-ESR": "llm_esr"}


def short_name(dataset):
    return SHORT[DATASETS[dataset]["recbole"]]


def write_summary(model, dataset, seed, valid, test, summary_dir="baselines/work/results", **extra):
    short = short_name(dataset)
    out = resolve(summary_dir) / f"{KEY[model]}_{short}_s{int(seed)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "dataset": short, "seed": int(seed), "valid": valid, "test": test, **extra}
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("summary ->", out, flush=True)
    return out
