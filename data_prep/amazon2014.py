#!/usr/bin/env python3
"""Preprocess one Amazon-2014 category (McAuley et al.) into chronological user sequences.

Input: the official 5-core review file `reviews_<Category>_5.json.gz` (one JSON object
per line) and the metadata file `meta_<Category>.json.gz` (one Python-dict literal per
line, parsed with ast.literal_eval, not json).

Steps (identical to the pipeline that produced the paper's data):
  1. read (reviewerID, asin, unixReviewTime, overall); iterate the 5-core filter until
     stable (a no-op on the official 5-core files, kept as a guard);
  2. sort by (reviewerID, time); number users and items 1..N in first-seen order of that
     sort (0 is the padding id everywhere downstream);
  3. per user: order by time, keep users with >= --min_seq_len interactions, keep the
     --max_seq_len most recent ones;
  4. leave-one-out split: the last item is test, the second-to-last is validation.

Outputs in <out>/<dataset>/:
  sequences.json   {user_id: [item_id, ...]}           chronological, <= max_seq_len
  timestamps.json  {user_id: [unix_time, ...]}         aligned position by position
  splits.json      {user_id: {"train": [...], "val": i, "test": j}}
  id_maps.json     {"user2id": {reviewerID: id}, "item2id": {asin: id}}
  item_meta.parquet  item_id, asin, title, brand, category_main, description_text, image_url
  stats.json       counts. n_interactions_after_kcore is counted BEFORE the max_seq_len
                   truncation; the paper's dataset table counts after it.

The timestamps used to be written by a second script that replayed this sort; here they
come from the same sorted frame as the items, so the two files are aligned by construction.
Amazon-2014 review times have a resolution of one day.

Example:
  python data_prep/amazon2014.py --dataset beauty2014 \
      --reviews data/raw/amazon2014/reviews_Beauty_5.json.gz \
      --meta data/raw/amazon2014/meta_Beauty.json.gz --out data/processed
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
from pathlib import Path

import pandas as pd


def iter_json_lines(path: Path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def iter_pydict_lines(path: Path):
    """Amazon-2014 meta files are Python-dict literals (single quotes)."""
    op = gzip.open if str(path).endswith(".gz") else open
    n_bad = 0
    with op(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield ast.literal_eval(line)
            except Exception:
                n_bad += 1
                continue
    if n_bad:
        print(f"[meta] {n_bad} unparseable lines skipped", flush=True)


def k_core_filter(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    while True:
        n0 = len(df)
        uc = df.groupby("user_id")["item_asin"].transform("count")
        ic = df.groupby("item_asin")["user_id"].transform("count")
        df = df[(uc >= k) & (ic >= k)].copy()
        if len(df) == n0 or len(df) == 0:
            return df


def load_reviews(path: Path) -> pd.DataFrame:
    rows = []
    for i, o in enumerate(iter_json_lines(path)):
        uid = o.get("reviewerID")
        asin = o.get("asin")
        ts = o.get("unixReviewTime")
        if uid is None or asin is None or ts is None:
            continue
        rows.append((uid, asin, int(ts), float(o.get("overall", 0.0))))
        if i % 500_000 == 0 and i > 0:
            print(f"  [{i:,} lines]", flush=True)
    return pd.DataFrame.from_records(rows, columns=["user_id", "item_asin", "timestamp", "rating"])


def build_sequences(reviews: pd.DataFrame, k_core=5, min_seq_len=5, max_seq_len=50):
    """Return (reviews_after_kcore, user2id, item2id, sequences, timestamps, splits)."""
    reviews = k_core_filter(reviews, k=k_core)
    reviews = reviews.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    user_ids = reviews.user_id.unique().tolist()
    item_asins = reviews.item_asin.unique().tolist()
    user2id = {u: i + 1 for i, u in enumerate(user_ids)}
    item2id = {a: i + 1 for i, a in enumerate(item_asins)}
    reviews["u"] = reviews.user_id.map(user2id)
    reviews["i"] = reviews.item_asin.map(item2id)

    sequences: dict[int, list[int]] = {}
    timestamps: dict[int, list[int]] = {}
    for u, g in reviews.groupby("u"):
        # The same per-user sort the released data was built with (pandas default sort on
        # one column); items and timestamps are read from the same sorted frame.
        g = g.sort_values("timestamp")
        seq = g["i"].tolist()
        if len(seq) >= min_seq_len:
            sequences[int(u)] = seq[-max_seq_len:]
            timestamps[int(u)] = g["timestamp"].tolist()[-max_seq_len:]

    splits = {}
    for u, seq in sequences.items():
        if len(seq) < 3:
            continue
        splits[u] = {"train": seq[:-2], "val": seq[-2], "test": seq[-1]}
    return reviews, user2id, item2id, sequences, timestamps, splits


def join_cats(cats):
    # categories is a list of category paths; keep the first path, joined with " > "
    if isinstance(cats, list) and cats:
        flat = cats[0] if isinstance(cats[0], list) else cats
        return " > ".join(str(c) for c in flat) if isinstance(flat, list) else str(flat)
    return ""


def join_desc(d):
    if isinstance(d, list):
        return " ".join(str(x) for x in d)
    return d if isinstance(d, str) else ""


def load_meta(path: Path, item2id: dict) -> pd.DataFrame:
    meta_rows = []
    for o in iter_pydict_lines(path):
        asin = o.get("asin")
        if asin is None or asin not in item2id:
            continue
        meta_rows.append({
            "item_id": item2id[asin],
            "asin": asin,
            "title": o.get("title", "") or "",
            "brand": o.get("brand", "") or "",
            "category_main": join_cats(o.get("categories")),
            "description_text": join_desc(o.get("description"))[:2000],
            "image_url": o.get("imUrl") or "",
        })
    return pd.DataFrame.from_records(meta_rows).drop_duplicates("item_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="output subdirectory, e.g. beauty2014")
    ap.add_argument("--reviews", required=True, help="reviews_<Category>_5.json.gz")
    ap.add_argument("--meta", required=True, help="meta_<Category>.json.gz")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--k_core", type=int, default=5)
    ap.add_argument("--min_seq_len", type=int, default=5)
    ap.add_argument("--max_seq_len", type=int, default=50)
    args = ap.parse_args()

    out_dir = Path(args.out) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] reviews from {args.reviews}", flush=True)
    reviews = load_reviews(Path(args.reviews))
    print(f"  {len(reviews):,} interactions, {reviews.user_id.nunique():,} users, "
          f"{reviews.item_asin.nunique():,} items", flush=True)
    reviews, user2id, item2id, sequences, timestamps, splits = build_sequences(
        reviews, args.k_core, args.min_seq_len, args.max_seq_len)
    print(f"[k-core={args.k_core}] {len(reviews):,} interactions, {len(user2id):,} users, "
          f"{len(item2id):,} items; {len(sequences):,} users with len>={args.min_seq_len}", flush=True)

    print(f"[load] meta from {args.meta}", flush=True)
    meta = load_meta(Path(args.meta), item2id)
    print(f"[meta] {len(meta):,} items have metadata (of {len(item2id):,})", flush=True)

    with open(out_dir / "sequences.json", "w") as f:
        json.dump({str(k): v for k, v in sequences.items()}, f)
    with open(out_dir / "splits.json", "w") as f:
        json.dump({str(k): v for k, v in splits.items()}, f)
    with open(out_dir / "timestamps.json", "w") as f:
        json.dump({str(k): v for k, v in timestamps.items()}, f)
    with open(out_dir / "id_maps.json", "w") as f:
        json.dump({"user2id": user2id, "item2id": item2id}, f)
    meta.to_parquet(out_dir / "item_meta.parquet")

    stats = {
        "n_users": len(user2id),
        "n_items": len(item2id),
        "n_interactions_after_kcore": int(len(reviews)),
        "n_users_with_split": len(splits),
        "n_items_with_meta": int(len(meta)),
        "avg_seq_len": float(sum(len(v) for v in sequences.values()) / max(len(sequences), 1)),
        "min_seq_len": args.min_seq_len,
        "max_seq_len": args.max_seq_len,
        "source": "amazon_2014_he_mcauley",
        "reviews_file": str(args.reviews),
    }
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("[stats]", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
