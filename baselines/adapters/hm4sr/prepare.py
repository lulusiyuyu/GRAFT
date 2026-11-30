"""Build the HM4SR input directory for one dataset (CPU only).

HM4SR reads a plain RecBole `.inter` file plus four side files from ./dataset/<name>/
(relative to the working directory), and splits the data itself with RecBole's
leave-one-out by time (eval_args LS valid_and_test, order TO). This script writes,
under <work_dir>/dataset/<name>/ (name = beauty2014, toys2014, games2014, home2014,
microlens100k):

  <name>.inter   user_id:token item_id:token timestamp:float, with OUR user/item ids
                 Amazon: every 5-core review of a user/item in id_maps.json, real
                 unixReviewTime (day resolution), raw-file order, (user, item) de-duplicated.
                 MicroLens: sequences.json with ordinal positions 1, 2, ... as timestamps.
  txt_emb.pt     (n_items+1, 256) frozen text channel (vlm_emb.npy channel 0)
  img_emb.pt     (n_items+1, 256) frozen image channel (vlm_emb.npy channel 1)
  cat.pt         (n_items+1, C) multi-hot top-100 categories (Amazon) / tags (MicroLens)
  interval_num   max log2(gap + 1) over consecutive interactions (sizes the time table)
  minmax_num     (min_day, max_day)
  MANIFEST.json  sha256 of every file, split audit

The three tables are written in HM4SR's own RecBole internal-id order (first-seen order
of the .inter file), which is what HM4SR indexes them with; every row is checked
against vlm_emb.npy. (Writing them in our item-id order silently permutes the content
features; the paper's numbers come from the internal-id-ordered tables.)

Examples (from the repository root):
  python -m baselines.adapters.hm4sr.prepare --dataset beauty \
      --reviews data/raw/amazon2014/reviews_Beauty_5.json.gz
  python -m baselines.adapters.hm4sr.prepare --dataset microlens \
      --item_feature data/raw/microlens1m/item_feature.parquet
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines.adapters.common import DATASETS, processed_name, resolve
from baselines.adapters.hm4sr import categories
from baselines.adapters.hm4sr.upstream import use_fork

AMAZON = ("beauty", "toys", "games", "home")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def amazon_rows(reviews_gz, user2id: dict, item2id: dict):
    """(user, item, unix_time) for every review inside the id maps, raw-file order,
    first occurrence of each (user, item) kept."""
    seen, rows = set(), []
    with gzip.open(reviews_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            u, a, t = o.get("reviewerID"), o.get("asin"), o.get("unixReviewTime")
            if u in user2id and a in item2id and t is not None:
                key = (user2id[u], item2id[a])
                if key not in seen:
                    seen.add(key)
                    rows.append((key[0], key[1], int(t)))
    return rows


def microlens_rows(sequences: dict):
    return [(int(u), int(i), pos) for u in sorted(sequences, key=int)
            for pos, i in enumerate(sequences[u], start=1)]


def write_inter(path, rows):
    with open(path, "w") as f:
        f.write("user_id:token\titem_id:token\ttimestamp:float\n")
        for u, i, t in rows:
            f.write(f"{u}\t{i}\t{t}\n")


def time_pickles(inter_path):
    """interval_num = max over users of max log2(dt + 1) between consecutive (sorted)
    timestamps; minmax_num = (min_day, max_day), day = unix // 86400."""
    user_ts, all_ts = defaultdict(list), []
    with open(inter_path) as f:
        next(f)
        for line in f:
            u, _i, t = line.rstrip("\n").split("\t")
            t = float(t)
            user_ts[u].append(t)
            all_ts.append(t)
    max_interval = 0.0
    for ts in user_ts.values():
        ts.sort()
        for a, b in zip(ts[:-1], ts[1:]):
            max_interval = max(max_interval, math.log2((b - a) + 1))
    return float(max_interval), (int(min(all_ts) // 86400), int(max(all_ts) // 86400))


def load_internal(config_file, name, work_dir):
    """Load the dataset through the HM4SR fork (CPU) to read its internal item ids."""
    use_fork("HM4SR")
    from recbole.config import Config
    from recbole.data import create_dataset
    from recbole_model.HM4SR import HM4SR

    sys.argv = sys.argv[:1]  # RecBole would otherwise parse our --key=value flags as config
    cfg = Config(model=HM4SR, dataset=name, config_file_list=[str(config_file)],
                 config_dict={"gpu_id": "", "use_gpu": False, "device": "cpu",
                              "data_path": str(work_dir / "dataset") + "/"})
    return cfg, create_dataset(cfg)


def split_audit(cfg, dataset, splits: dict):
    """How many users get the same validation / test target as our pre-split files."""
    from recbole.data import data_preparation

    _tr, valid, test = data_preparation(cfg, dataset)

    def targets(loader):
        out = {}
        for inter, _h, pos_u, pos_i in loader:
            users = dataset.id2token(dataset.uid_field, inter[dataset.uid_field][pos_u.long()].numpy())
            items = dataset.id2token(dataset.iid_field, pos_i.long().numpy())
            out.update((str(u), int(i)) for u, i in zip(users, items))
        return out

    v, t = targets(valid), targets(test)
    return {"users": len(splits),
            "valid_matches": sum(v.get(u) == int(s["val"]) for u, s in splits.items()),
            "test_matches": sum(t.get(u) == int(s["test"]) for u, s in splits.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=[d for d in DATASETS if d in AMAZON + ("microlens",)])
    ap.add_argument("--config", default=None, help="default configs/baselines/hm4sr_<dataset>.yaml")
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--reviews", default=None, help="Amazon: reviews_<Category>_5.json.gz")
    ap.add_argument("--item_feature", default=None, help="MicroLens: MicroLens-1M item_feature.parquet (tags)")
    ap.add_argument("--work_dir", default="baselines/work/hm4sr")
    ap.add_argument("--topc", type=int, default=100)
    ap.add_argument("--skip_audit", action="store_true", help="skip the (slow) split audit")
    a = ap.parse_args(argv)

    import torch

    name = processed_name(a.dataset)
    proc = resolve(a.processed_root) / name
    work = resolve(a.work_dir)
    out = work / "dataset" / name
    out.mkdir(parents=True, exist_ok=True)
    config_file = resolve(a.config or f"configs/baselines/hm4sr_{a.dataset}.yaml")
    id_maps = json.loads((proc / "id_maps.json").read_text())
    n_items = len(id_maps["item2id"])

    if a.dataset == "microlens":
        rows = microlens_rows(json.loads((proc / "sequences.json").read_text()))
    else:
        if not a.reviews:
            ap.error("--reviews is required for Amazon datasets")
        rows = amazon_rows(resolve(a.reviews), id_maps["user2id"], id_maps["item2id"])
    inter = out / f"{name}.inter"
    write_inter(inter, rows)
    print(f"[hm4sr.prepare] {inter}: {len(rows)} interactions", flush=True)

    if a.dataset == "microlens":
        # every gap between ordinal positions is 1: log2(1 + 1) = 1; days are all 0
        interval_num, minmax = 1.0, (0, 0)
        cat_our = categories.microlens_tags(resolve(a.item_feature), id_maps["item2id"], n_items, a.topc)
    else:
        interval_num, minmax = time_pickles(inter)
        cat_our = categories.amazon_categories(proc / "item_meta.parquet", n_items, a.topc)
    with open(out / "interval_num", "wb") as f:
        pickle.dump(interval_num, f)
    with open(out / "minmax_num", "wb") as f:
        pickle.dump(minmax, f)

    cfg, dataset = load_internal(config_file, name, work)
    tokens = list(dataset.field2id_token[dataset.iid_field])
    vlm = np.load(proc / "vlm_emb.npy")
    assert vlm.shape[0] == n_items + 1 and vlm.shape[1] >= 2, vlm.shape
    vlm32 = vlm[:, :2].astype(np.float32)
    txt = categories.reindex_rows(vlm32[:, 0], tokens)
    img = categories.reindex_rows(vlm32[:, 1], tokens)
    cat = categories.reindex_rows(cat_our, tokens)
    our = np.array([int(t) for t in tokens[1:]])
    assert np.array_equal(txt[1:], vlm32[our, 0]) and np.array_equal(img[1:], vlm32[our, 1]), \
        "feature rows are not aligned with HM4SR's internal item ids"
    torch.save(torch.from_numpy(txt), out / "txt_emb.pt")
    torch.save(torch.from_numpy(img), out / "img_emb.pt")
    torch.save(torch.from_numpy(cat), out / "cat.pt")

    manifest = {"dataset": name, "interactions": len(rows), "n_items": len(tokens) - 1,
                "timestamps": "ordinal positions" if a.dataset == "microlens" else "unixReviewTime (days)",
                "interval_num": interval_num, "minmax_num": list(minmax),
                "feature_order": "HM4SR RecBole internal item id (row 0 = padding)",
                "items_with_category": int((cat[1:].sum(1) > 0).sum())}
    if not a.skip_audit:
        manifest["split_audit"] = split_audit(cfg, dataset, json.loads((proc / "splits.json").read_text()))
    manifest["sha256"] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != "MANIFEST.json"}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, sort_keys=True), flush=True)
    if a.dataset == "microlens" and "split_audit" in manifest:
        s = manifest["split_audit"]
        if s["valid_matches"] != s["users"] or s["test_matches"] != s["users"]:
            raise RuntimeError(f"MicroLens split differs from the pre-split files: {s}")


if __name__ == "__main__":
    main()
