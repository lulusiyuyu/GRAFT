#!/usr/bin/env python3
"""Leave-one-out split -> RecBole pre-split ("benchmark") atomic files + reindexed features.

Writes, under <out_dir>/<dataset>/:
  <dataset>.train.inter   one row per training prefix of each user's TRAIN part
  <dataset>.valid.inter   one row per user: history items[0..n-3] -> target items[n-2]
  <dataset>.test.inter    one row per user: history items[0..n-2] -> target items[n-1]
  vlm_emb_recbole.npy     frozen item features (N+1, 3, 256): text / image / fused
  trans_nbr_recbole.npy   successor graph, top-20 successor ids    (N+1, 20) int64
  trans_cnt_recbole.npy   successor graph, transition counts       (N+1, 20) float32
  vlm_nbr_recbole.npy     content graph, top-20 cosine neighbours   (N+1, 20) int64
  vlm_cos_recbole.npy     content graph, clamped cosines            (N+1, 20) float32
  our2rb_itemid.npy, rb2our_itemid.npy   preprocessing id <-> RecBole internal id
and <meta_dir>/<dataset>_meta.json with the counts and the checks below.

Columns of every .inter file: user_id:token, item_id_list:token_seq (history, at most
--max_len most recent items), interval_list:float_seq (time-interval bucket of every
history position, see _common.interval_buckets), item_id:token (target),
timestamp:float (target time).

RecBole 1.2.0 semantics this relies on (checked in its source):
  * with `benchmark_filename` set, SequentialDataset neither augments nor re-splits;
    every row is one (history -> target) instance;
  * tokens are remapped to internal ids by pd.factorize over the concatenated token
    stream (train -> valid -> test; target column, then history column), +1, with
    [PAD] = 0. The map is data dependent, so it is read back after a real load and all
    feature rows and neighbour ids are re-indexed with it.

The input directory is the output of amazon2014.py (or microlens.py) plus the features
and graphs: vlm_emb.npy (extract_qwen3vl.py) and the four graph files (build_graphs.py).

Example:
  python data_prep/build_atomic.py --dataset beauty --src_dir data/processed/beauty2014 \
      --out_dir dataset --meta_dir data
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import INTER_HEADER, interval_buckets, load_benchmark_dataset  # noqa: E402

FEATURE_FILES = {
    # output name             : (input name in src_dir, holds neighbour ids?)
    "vlm_emb_recbole.npy": ("vlm_emb.npy", False),
    "trans_nbr_recbole.npy": ("trans_neighbors_k20_window5.npy", True),
    "trans_cnt_recbole.npy": ("trans_neighbors_k20_window5_count.npy", False),
    "vlm_nbr_recbole.npy": ("vlm_neighbors_k20_ch2.npy", True),
    "vlm_cos_recbole.npy": ("vlm_neighbors_k20_ch2_cos.npy", False),
}


def load_src(src_dir):
    def rd(name):
        with open(os.path.join(src_dir, name)) as f:
            return json.load(f)
    return rd("sequences.json"), rd("splits.json"), rd("timestamps.json"), rd("id_maps.json"), rd("stats.json")


def verify_split(sequences, splits):
    """train + [val] + [test] must reconstruct each user's full sequence."""
    bad = 0
    for u, full in sequences.items():
        s = splits[u]
        if list(s["train"]) + [s["val"], s["test"]] != list(full):
            bad += 1
    if bad:
        raise SystemExit(f"[FATAL] split inconsistent for {bad} users; refuse to build.")
    print(f"[ok] split reconstructs full sequence for all {len(sequences)} users")


def build_inter_files(sequences, timestamps, out_ds, dataset, max_len, time_n_buckets=64, time_scale=2.0):
    """Write train/valid/test .inter files. Tokens are the preprocessing ids as strings."""
    sep = "\t"

    def clip(xs):
        return xs[-max_len:] if len(xs) > max_len else xs

    def hist_str(items):
        return " ".join(str(x) for x in clip(items))

    def ival_str(ts_hist):
        # clipped with the same -max_len slice as the items, so position j of
        # interval_list belongs to position j of item_id_list
        return " ".join(str(int(b)) for b in interval_buckets(clip(ts_hist), time_n_buckets, time_scale))

    counts = {"train": 0, "valid": 0, "test": 0}
    files = {k: open(os.path.join(out_ds, f"{dataset}.{k}.inter"), "w") for k in counts}
    for fh in files.values():
        fh.write(INTER_HEADER + "\n")

    def row(part, u, items, ts, idx):
        files[part].write(sep.join([u, hist_str(items[:idx]), ival_str(ts[:idx]),
                                    str(items[idx]), str(int(ts[idx]))]) + "\n")
        counts[part] += 1

    for u in sorted(sequences.keys(), key=lambda x: int(x)):  # ascending user id
        items = list(sequences[u])
        ts = list(timestamps[u])
        n = len(items)
        for t in range(1, n - 2):  # training targets: train positions 1..n-3
            row("train", u, items, ts, t)
        row("valid", u, items, ts, n - 2)
        row("test", u, items, ts, n - 1)

    for fh in files.values():
        fh.close()
    print(f"[ok] wrote .inter rows: {counts}")
    return counts


def id_maps_from_dataset(dataset_obj):
    """(our2rb, rb2our) from a loaded RecBole dataset; -1 marks an id that never occurs."""
    tok2id = dataset_obj.field2token_id[dataset_obj.iid_field]
    rb_item_num = dataset_obj.item_num  # includes PAD
    n_our = max(int(t) for t in tok2id if t != "[PAD]") + 1
    our2rb = np.full(n_our, -1, dtype=np.int64)
    for tok, rid in tok2id.items():
        if tok != "[PAD]":
            our2rb[int(tok)] = rid
    rb2our = np.zeros(rb_item_num, dtype=np.int64)
    for our_id in range(1, n_our):
        if our2rb[our_id] >= 0:
            rb2our[our2rb[our_id]] = our_id
    return our2rb, rb2our


def reindex_rows(arr, rb2our):
    """Rows indexed by preprocessing id -> rows indexed by RecBole id (row 0 = PAD = 0)."""
    out = np.zeros((len(rb2our),) + arr.shape[1:], dtype=arr.dtype)
    out[1:] = arr[rb2our[1:]]
    return out


def remap_neighbor_ids(nbr, our2rb):
    """Neighbour entries are preprocessing ids; map them to RecBole ids (0 and unknown -> 0)."""
    out = np.zeros_like(nbr)
    n_our = len(our2rb)
    valid = (nbr > 0) & (nbr < n_our)
    mapped = np.where(valid, our2rb[np.clip(nbr, 0, n_our - 1)], 0)
    out[...] = np.where(mapped >= 0, mapped, 0)
    return out


def reindex_features(dataset_obj, src_dir, out_ds, feature_files=FEATURE_FILES):
    our2rb, rb2our = id_maps_from_dataset(dataset_obj)
    missing = int((our2rb[1:] < 0).sum())
    if missing:
        print(f"[warn] {missing} items never appear in any .inter row; their feature rows are dropped.")
    shapes = {}
    for out_name, (in_name, is_nbr) in feature_files.items():
        arr = reindex_rows(np.load(os.path.join(src_dir, in_name)), rb2our)
        if is_nbr:
            arr = remap_neighbor_ids(arr, our2rb)
        np.save(os.path.join(out_ds, out_name), arr)
        shapes[out_name] = arr.shape
    np.save(os.path.join(out_ds, "our2rb_itemid.npy"), our2rb)
    np.save(os.path.join(out_ds, "rb2our_itemid.npy"), rb2our)
    for k, v in shapes.items():
        print(f"      {k}: {v}")
    return our2rb, rb2our, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="RecBole dataset name, e.g. beauty, toys2014")
    ap.add_argument("--src_dir", required=True, help="preprocessed directory (amazon2014.py / microlens.py output)")
    ap.add_argument("--out_dir", default="dataset", help="RecBole data_path root; files go to <out_dir>/<dataset>/")
    ap.add_argument("--meta_dir", default="data", help="where <dataset>_meta.json is written")
    ap.add_argument("--max_len", type=int, default=50)
    args = ap.parse_args()

    out_ds = os.path.join(args.out_dir, args.dataset)
    os.makedirs(out_ds, exist_ok=True)
    os.makedirs(args.meta_dir, exist_ok=True)

    print(f"== build_atomic: {args.dataset} ==")
    sequences, splits, timestamps, _id_maps, stats = load_src(args.src_dir)
    verify_split(sequences, splits)
    counts = build_inter_files(sequences, timestamps, out_ds, args.dataset, args.max_len)

    dataset_obj = load_benchmark_dataset(args.dataset, args.out_dir, args.max_len)
    our2rb, _rb2our, missing = reindex_features(dataset_obj, args.src_dir, out_ds)

    n_users, n_items = stats["n_users"], stats["n_items"]
    fsl = list(dataset_obj.file_size_list)  # [train, valid, test]
    checks = [
        ("item_num == n_items+1 (pad)", dataset_obj.item_num, n_items + 1),
        ("user_num == n_users+1 (pad)", dataset_obj.user_num, n_users + 1),
        ("test instances == n_users (LOO 1/user)", counts["test"], n_users),
        ("valid instances == n_users", counts["valid"], n_users),
        ("file_size_list[test] == n_users", fsl[2], n_users),
        ("file_size_list[valid] == n_users", fsl[1], n_users),
        ("file_size_list[train] == aug count", fsl[0], counts["train"]),
    ]
    all_pass = True
    print("\n==== VERIFICATION vs stats.json ====")
    for name, got, exp in checks:
        ok = got == exp
        all_pass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} expected={exp}")
    print(f"==== OVERALL: {'PASS' if all_pass else 'FAIL'} ====\n")

    tok2id = dataset_obj.field2token_id[dataset_obj.iid_field]
    first_user = sorted(sequences.keys(), key=lambda x: int(x))[:1]
    meta = {
        "dataset": args.dataset,
        "n_users_ours": n_users,
        "n_items_ours": n_items,
        "n_interactions_ours": stats.get("n_interactions_after_kcore"),
        "recbole_user_num_with_pad": dataset_obj.user_num,
        "recbole_item_num_with_pad": dataset_obj.item_num,
        "n_test_users": counts["test"],
        "n_valid_users": counts["valid"],
        "n_train_aug_instances": counts["train"],
        "file_size_list_train_valid_test": fsl,
        "max_item_list_length": args.max_len,
        "items_missing_from_inter": missing,
        "token_id_rule": (
            "pd.factorize first-seen order over concat(item_id col, then "
            "item_id_list col) across train->valid->test rows; [PAD]=0 prepended."
        ),
        "token_id_examples": {tok: int(tok2id[tok]) for tok in ["[PAD]"] + [str(i) for i in first_user]},
        "our_item1_token_to_recbole_id": int(our2rb[1]),
        "verification_pass": bool(all_pass),
    }
    meta_path = os.path.join(args.meta_dir, f"{args.dataset}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[ok] wrote {meta_path}")
    if not all_pass:
        raise SystemExit("[FATAL] verification failed; see above.")
    print("[done] all checks pass.")


if __name__ == "__main__":
    main()
