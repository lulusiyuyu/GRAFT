#!/usr/bin/env python3
"""Text features for the text-based baselines (UniSRec, TedRec): <dataset>.feat1CLS.

Both baselines read item text features with
    np.fromfile(f"{data_path}/{dataset}.{plm_suffix}", np.float32).reshape(-1, plm_size)
and index the rows by the item TOKEN (our preprocessing id), not by RecBole's internal id.
We write channel 0 (text) of the same frozen features GRAFT uses, vlm_emb_recbole.npy
(indexed by RecBole id), scattered to preprocessing-id rows with rb2our_itemid.npy.
Output: raw float32, shape (max_our_id + 1, 256); row 0 (pad) is zero. CPU only.

Example:
  python data_prep/make_text_feat.py --dataset_root dataset --datasets beauty toys2014 games2014 home2014 microlens100k
"""
import argparse
import os

import numpy as np

TEXT_CHANNEL = 0  # vlm_emb_recbole channels: [text, image, fused]


def build(dataset_root, ds):
    d = os.path.join(dataset_root, ds)
    vlm = np.load(os.path.join(d, "vlm_emb_recbole.npy"))  # (item_num, 3, 256), RecBole-id order
    rb2our = np.load(os.path.join(d, "rb2our_itemid.npy"))  # internal id -> preprocessing id
    item_num, _, dim = vlm.shape
    text = vlm[:, TEXT_CHANNEL, :].astype(np.float32)
    feat = np.zeros((int(rb2our.max()) + 1, dim), dtype=np.float32)
    for internal_id in range(1, item_num):  # internal id 0 is PAD
        feat[int(rb2our[internal_id])] = text[internal_id]
    out = os.path.join(d, f"{ds}.feat1CLS")
    feat.tofile(out)
    reloaded = np.fromfile(out, dtype=np.float32).reshape(-1, dim)  # read back as the baselines do
    probe = item_num // 2
    assert reloaded.shape[0] == feat.shape[0]
    assert np.allclose(reloaded[int(rb2our[probe])], text[probe]), "round-trip mismatch"
    print(f"[{ds}] rows={feat.shape[0]} dim={dim} nonzero_rows={int((np.linalg.norm(feat, axis=1) > 0).sum())} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--datasets", nargs="+", default=["beauty", "toys2014", "games2014", "home2014", "microlens100k"])
    a = ap.parse_args()
    for ds in a.datasets:
        build(a.dataset_root, ds)


if __name__ == "__main__":
    main()
