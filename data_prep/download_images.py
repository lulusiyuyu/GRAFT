#!/usr/bin/env python3
"""Download the product images of an Amazon-2014 dataset (imUrl in the metadata).

Saves <processed_dir>/images/<asin>.jpg and skips images that are already cached.
Many 2014 image URLs no longer resolve; items without an image fall back to text in
extract_qwen3vl.py (the image channel then repeats the text feature). For the paper's
Beauty run 12,066 of 12,101 items had an image. Product images are Amazon's content and
are not redistributed with this repository.

Example:
  python data_prep/download_images.py --processed_dir data/processed/beauty2014 \
      [--proxy http://host:port]
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def fetch_one(url: str, dest: Path, timeout: int, proxies=None) -> tuple[Path, str]:
    import requests

    if dest.exists() and dest.stat().st_size > 1024:
        return dest, "skip"
    try:
        r = requests.get(url, timeout=timeout, proxies=proxies)
        if r.status_code == 200 and len(r.content) > 1024:
            dest.write_bytes(r.content)
            return dest, "ok"
        return dest, f"http_{r.status_code}_size_{len(r.content)}"
    except Exception as e:
        return dest, f"err_{type(e).__name__}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed_dir", required=True, help="directory with item_meta.parquet")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--proxy", default=None, help="optional HTTP(S) proxy URL used for every request")
    args = ap.parse_args()

    import pandas as pd

    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    meta = pd.read_parquet(Path(args.processed_dir) / "item_meta.parquet")
    if args.limit:
        meta = meta.head(args.limit)
    out_dir = Path(args.processed_dir) / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for _, r in meta.iterrows():
        url = r.get("image_url") or ""
        asin = r.get("asin") or ""
        if url and asin:
            todo.append((url, out_dir / f"{asin}.jpg"))
    print(f"[plan] {len(todo)} images to fetch ({sum(1 for _, d in todo if d.exists())} cached)")

    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, url, d, args.timeout, proxies) for url, d in todo]
        for i, f in enumerate(as_completed(futs)):
            _, status = f.result()
            counts[status if status in ("ok", "skip") else "fail"] += 1
            if (i + 1) % 100 == 0:
                print(f"[progress] {i + 1}/{len(todo)} ok={counts['ok']} skip={counts['skip']} "
                      f"fail={counts['fail']} dt={time.time() - t0:.0f}s", flush=True)
    print(f"[done] ok={counts['ok']} skip={counts['skip']} fail={counts['fail']} dt={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
