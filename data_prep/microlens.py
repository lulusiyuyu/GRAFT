#!/usr/bin/env python3
"""Prepare MicroLens-100K (official release) for full-rank sequential recommendation.

Inputs in --raw_dir (from the official MicroLens release, see data_prep/README.md):
  pairs.tsv      one line per user: "<user> <item> <item> ..." in interaction order
  features/      MicroLens-100k_title_en_text_features_BgeM3.npy
                 MicroLens-100k_image_features_CLIPRN50.npy
                 MicroLens-100k_video_features_VideoMAE.npy
                 (extracted from features.zip if the directory is missing)

Steps (all CPU, deterministic):
  1. iterative 5-core on the given order (items with < k occurrences are dropped, then
     users with < k items, until stable); items renumbered 1..N in increasing original id,
     users 1..U in file order;
  2. leave-one-out split; the source has no absolute timestamps, so timestamps.json holds
     ordinal positions 1..n (the MicroLens config turns the time-gated experts off);
  3. each official feature is reduced to 256 dimensions with randomized PCA
     (random_state = --pca_seed + channel index) and L2-normalized; the channels are
     [BGE-M3 text, CLIP-RN50 image, VideoMAE video] -- channel 2 is video, not a fused
     text+image embedding as on Amazon;
  4. content graph: top-20 cosine neighbours on channel 2 (numpy, CPU); successor graph
     with window 5, as for Amazon;
  5. with --build_atomic, data_prep/build_atomic.py writes the RecBole files.

Note: histories are not cut to 50 here; build_atomic.py keeps the 50 most recent items of
every history, which is why the paper's interaction count (702,319) is below
n_interactions_after_kcore (705,174).

Example:
  python data_prep/microlens.py --raw_dir data/raw/microlens100k \
      --processed_dir data/processed/microlens100k --build_atomic
"""
import argparse
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# The released features were computed with numpy's OpenBLAS running 40 threads. OpenBLAS
# results depend on the thread count (other counts move the PCA output by ~1e-4), so the
# count is fixed here before numpy loads; set OPENBLAS_NUM_THREADS yourself to override.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "40")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FEATURES = ["MicroLens-100k_title_en_text_features_BgeM3.npy",
            "MicroLens-100k_image_features_CLIPRN50.npy",
            "MicroLens-100k_video_features_VideoMAE.npy"]


def load_sequences(path):
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            parts = [int(x) for x in line.split()]
            if len(parts) >= 2:
                rows.append((parts[0], parts[1:]))
    return rows


def iterative_kcore(rows, k):
    current = rows
    while True:
        freq = Counter(item for _user, seq in current for item in seq)
        valid = {item for item, count in freq.items() if count >= k}
        updated = [(user, [item for item in seq if item in valid]) for user, seq in current]
        updated = [(user, seq) for user, seq in updated if len(seq) >= k]
        if len(updated) == len(current) and all(
            old_user == new_user and len(old_seq) == len(new_seq)
            for (old_user, old_seq), (new_user, new_seq) in zip(current, updated)
        ):
            return updated
        current = updated


def project(source, original_ids, seed):
    from sklearn.decomposition import PCA

    matrix = np.asarray(source[np.asarray(original_ids) - 1], dtype=np.float32)
    pca = PCA(n_components=256, svd_solver="randomized", random_state=seed)
    projected = pca.fit_transform(matrix).astype(np.float32)
    projected /= np.linalg.norm(projected, axis=1, keepdims=True).clip(min=1e-8)
    return projected, float(pca.explained_variance_ratio_.sum())


def content_neighbors(embedding, k=20, chunk=1024):
    n_items = len(embedding) - 1
    nbr = np.zeros((n_items + 1, k), dtype=np.int64)
    cos = np.zeros((n_items + 1, k), dtype=np.float32)
    bank = embedding[1:]
    for start in range(0, n_items, chunk):
        end = min(start + chunk, n_items)
        score = bank[start:end] @ bank.T
        local = np.arange(end - start)
        score[local, np.arange(start, end)] = -np.inf
        part = np.argpartition(score, -k, axis=1)[:, -k:]
        part_score = np.take_along_axis(score, part, axis=1)
        order = np.argsort(-part_score, axis=1)
        part = np.take_along_axis(part, order, axis=1)
        part_score = np.take_along_axis(part_score, order, axis=1)
        nbr[start + 1:end + 1] = part + 1
        cos[start + 1:end + 1] = np.maximum(part_score, 0)
    return nbr, cos


def transition_graph(splits, n_items, k=20, window=5):
    counts = defaultdict(Counter)
    for split in splits.values():
        train = split["train"]
        for pos, source in enumerate(train):
            for target in train[pos + 1:pos + 1 + window]:
                if source != target:
                    counts[source][target] += 1
    nbr = np.zeros((n_items + 1, k), dtype=np.int64)
    cnt = np.zeros((n_items + 1, k), dtype=np.float32)
    for item, values in counts.items():
        top = values.most_common(k)
        nbr[item, :len(top)] = [x[0] for x in top]
        cnt[item, :len(top)] = [x[1] for x in top]
    return nbr, cnt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", default="data/raw/microlens100k")
    parser.add_argument("--processed_dir", default="data/processed/microlens100k")
    parser.add_argument("--k_core", type=int, default=5)
    parser.add_argument("--pca_seed", type=int, default=42)
    parser.add_argument("--build_atomic", action="store_true")
    parser.add_argument("--dataset", default="microlens100k", help="RecBole dataset name for --build_atomic")
    parser.add_argument("--dataset_root", default="dataset")
    parser.add_argument("--meta_dir", default="data")
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    processed = Path(args.processed_dir)
    rows = iterative_kcore(load_sequences(raw / "pairs.tsv"), args.k_core)
    original_items = sorted({item for _user, seq in rows for item in seq})
    item_map = {item: idx + 1 for idx, item in enumerate(original_items)}
    remapped = [(idx + 1, [item_map[item] for item in seq]) for idx, (_user, seq) in enumerate(rows)]
    n_users, n_items = len(remapped), len(original_items)
    interactions = sum(len(seq) for _user, seq in remapped)

    processed.mkdir(parents=True, exist_ok=True)
    sequences = {str(user): seq for user, seq in remapped}
    splits = {str(user): {"train": seq[:-2], "val": seq[-2], "test": seq[-1]} for user, seq in remapped}
    timestamps = {str(user): list(range(1, len(seq) + 1)) for user, seq in remapped}
    id_maps = {
        "item2id": {str(original): mapped for original, mapped in item_map.items()},
        "user2id": {str(original_user): mapped for mapped, (original_user, _seq) in enumerate(rows, start=1)},
    }
    stats = {
        "n_users": n_users, "n_items": n_items,
        "n_interactions_after_kcore": interactions,
        "n_users_with_split": n_users, "n_items_with_meta": n_items,
        "avg_seq_len": interactions / n_users, "min_seq_len": args.k_core,
        "max_seq_len": max(len(seq) for _user, seq in remapped),
        "source": "microlens_100k_official_ordered_pairs",
        "reviews_file": "pairs.tsv",
        "timestamp_semantics": "ordinal sequence position; no absolute timestamps in source",
    }
    for name, payload in (("sequences.json", sequences), ("splits.json", splits),
                          ("timestamps.json", timestamps), ("id_maps.json", id_maps), ("stats.json", stats)):
        (processed / name).write_text(json.dumps(payload))

    feature_dir = raw / "features"
    if not feature_dir.exists() and (raw / "features.zip").exists():
        with zipfile.ZipFile(raw / "features.zip") as zf:
            zf.extractall(raw)
    sources = [np.load(feature_dir / name, mmap_mode="r") for name in FEATURES]

    channels, explained = [], []
    for idx, source in enumerate(sources):
        channel, ratio = project(source, original_items, args.pca_seed + idx)
        channels.append(channel)
        explained.append(ratio)
    vlm = np.zeros((n_items + 1, 3, 256), dtype=np.float32)
    vlm[1:] = np.stack(channels, axis=1)
    np.save(processed / "vlm_emb.npy", vlm)

    vlm_nbr, vlm_cos = content_neighbors(vlm[:, 2])
    np.save(processed / "vlm_neighbors_k20_ch2.npy", vlm_nbr)
    np.save(processed / "vlm_neighbors_k20_ch2_cos.npy", vlm_cos)
    trans_nbr, trans_cnt = transition_graph(splits, n_items)
    np.save(processed / "trans_neighbors_k20_window5.npy", trans_nbr)
    np.save(processed / "trans_neighbors_k20_window5_count.npy", trans_cnt)

    prep_meta = {
        **stats, "original_users": 100000, "original_items": 19738,
        "original_interactions": 719405, "k_core": args.k_core,
        "feature_channels": ["BGE-M3 text", "CLIP-RN50 image", "VideoMAE video"],
        "pca_dim": 256, "pca_seed": args.pca_seed,
        "pca_explained_variance": explained,
        "vlm_top1_cos_mean": float(vlm_cos[1:, 0].mean()),
    }
    (processed / "preparation_meta.json").write_text(json.dumps(prep_meta, indent=2) + "\n")
    print(json.dumps(prep_meta, indent=2))

    if args.build_atomic:
        import subprocess

        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_atomic.py"),
                        "--dataset", args.dataset, "--src_dir", str(processed),
                        "--out_dir", args.dataset_root, "--meta_dir", args.meta_dir], check=True)


if __name__ == "__main__":
    main()
