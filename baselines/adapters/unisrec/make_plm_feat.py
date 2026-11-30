#!/usr/bin/env python3
"""Write the UniSRec / TedRec text-feature file dataset/<ds>/<ds>.feat1CLS (CPU only).

UniSRec and TedRec read item text features with the same mechanism (upstream
data/dataset.py::load_plm_embedding):

    loaded = np.fromfile(f"{data_path}/{dataset}.{plm_suffix}", np.float32).reshape(-1, plm_size)
    mapped[internal_id] = loaded[int(token)]          # token = our item id

so the file is raw float32, row r = features of our item id r (row 0 = PAD, never read).
The source is the frozen text channel (channel 0) of dataset/<ds>/vlm_emb_recbole.npy, which
is in RecBole internal-id order; rb2our_itemid.npy scatters each internal row to its
our-id row. The result is the same 256-d text table every other baseline reads.

Usage:
  python -m baselines.adapters.unisrec.make_plm_feat --datasets beauty toys2014 games2014 \
      home2014 microlens100k [--data_root dataset]
"""
import argparse
import os

import numpy as np

from baselines.adapters.common import resolve

TEXT_CHANNEL = 0  # vlm_emb_recbole channels = [text, image, fused]


def build_feat(vlm, rb2our, channel=TEXT_CHANNEL):
    """(item_num, C, D) internal-id table + internal->our map -> (max_our+1, D) our-id table."""
    item_num, _, dim = vlm.shape
    text = vlm[:, channel, :].astype(np.float32)
    feat = np.zeros((int(rb2our.max()) + 1, dim), dtype=np.float32)
    for internal_id in range(1, item_num):  # internal id 0 is PAD and stays zero
        feat[int(rb2our[internal_id])] = text[internal_id]
    return feat


def build(ds, data_root):
    d = os.path.join(data_root, ds)
    vlm = np.load(os.path.join(d, "vlm_emb_recbole.npy"))
    rb2our = np.load(os.path.join(d, "rb2our_itemid.npy"))
    feat = build_feat(vlm, rb2our)
    out = os.path.join(d, f"{ds}.feat1CLS")
    feat.tofile(out)
    reloaded = np.fromfile(out, dtype=np.float32).reshape(-1, vlm.shape[2])
    assert reloaded.shape[0] == feat.shape[0]
    probe = vlm.shape[0] // 2
    assert np.allclose(reloaded[int(rb2our[probe])], vlm[probe, TEXT_CHANNEL]), "round-trip mismatch"
    nz = int((np.linalg.norm(feat, axis=1) > 0).sum())
    print(f"[{ds}] items(internal)={vlm.shape[0]} rows={feat.shape[0]} dim={feat.shape[1]} "
          f"nonzero={nz} (expect {vlm.shape[0] - 1}) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+",
                    default=["beauty", "toys2014", "games2014", "home2014", "microlens100k"])
    ap.add_argument("--data_root", default="dataset")
    a = ap.parse_args()
    for ds in a.datasets:
        build(ds, str(resolve(a.data_root)))


if __name__ == "__main__":
    main()
