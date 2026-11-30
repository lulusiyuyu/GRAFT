#!/usr/bin/env python3
"""Export the shared frozen text/image tables for the official DMMD4SR network (CPU only).

Writes <out_dir>/<ds>_text.pt and <ds>_image.pt: rows 1.. of dataset/<ds>/vlm_emb_recbole.npy
channels 0 (text) and 1 (image), i.e. RecBole internal-id order without the PAD row. The
upstream `replace_embedding` copies them into weight[1:-1] (the last row is the mask item),
and the model indexes by the same internal ids, so the tables are aligned by construction.

Usage:
  python -m baselines.adapters.dmmd4sr.prepare_features beauty toys2014 games2014 home2014 \
      microlens100k [--data_root dataset] [--out_dir baselines/work/dmmd4sr/features]
"""
import argparse

import numpy as np
import torch

from baselines.adapters.common import resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="RecBole dataset names")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--out_dir", default="baselines/work/dmmd4sr/features",
                    help="must match `dmmd_feature_dir` in configs/baselines/dmmd4sr_*.yaml")
    args = ap.parse_args()
    output = resolve(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        source = resolve(args.data_root) / dataset / "vlm_emb_recbole.npy"
        bank = np.load(source)
        if bank.ndim != 3 or bank.shape[1] < 2 or bank.shape[2] != 256:
            raise ValueError(f"Unexpected multimodal bank {source}: {bank.shape}")
        if not np.allclose(bank[0], 0):
            raise ValueError(f"Padding row is not zero: {source}")
        text = torch.from_numpy(bank[1:, 0, :].copy())
        image = torch.from_numpy(bank[1:, 1, :].copy())
        torch.save(text, output / f"{dataset}_text.pt")
        torch.save(image, output / f"{dataset}_image.pt")
        print(dataset, tuple(text.shape), tuple(image.shape))


if __name__ == "__main__":
    main()
