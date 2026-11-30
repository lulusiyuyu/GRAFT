#!/usr/bin/env python3
"""Build the two item graphs GRAFT reads, in preprocessing-id space.

Successor graph (behavior; Section 3 of the paper): count(a -> b) is the number of times
item b occurs within --window positions after item a in a user's ordered TRAIN part
(validation and test items are never used; immediate repeats are skipped). Each item keeps
its --k most frequent successors.
  trans_neighbors_k{k}_window{w}.npy        (N+1, k) int64    successor ids, 0 = empty
  trans_neighbors_k{k}_window{w}_count.npy  (N+1, k) float32  aligned counts

Content graph (Eq. knn): top-k cosine neighbours of every item on one channel of the frozen
features vlm_emb.npy (channel 2 = fused text+image, the one GRAFT uses). Self and items
without features (zero rows, including the pad row 0) are excluded; cosines are clamped
at 0.
  vlm_neighbors_k{k}_ch{c}.npy      (N+1, k) int64
  vlm_neighbors_k{k}_ch{c}_cos.npy  (N+1, k) float32

The content graph runs on CPU by default; --device cuda:N is faster. The released graphs
were computed on a GPU. A CPU rebuild gives the same neighbours except where two candidates
have (numerically) tied cosines, and cosines within ~1e-6; see data_prep/README.md.

Example:
  python data_prep/build_graphs.py --processed_dir data/processed/beauty2014
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def successor_graph(splits, n_items, k=20, window=5):
    trans = defaultdict(Counter)  # trans[a][b] = number of a -> b transitions
    for _u, sd in splits.items():
        tr = [int(x) for x in sd["train"] if int(x) > 0]
        L = len(tr)
        for i in range(L):
            ai = tr[i]
            for off in range(1, window + 1):
                j = i + off
                if j >= L:
                    break
                bj = tr[j]
                if bj == ai:
                    continue
                trans[ai][bj] += 1
    nbr = np.zeros((n_items + 1, k), dtype=np.int64)
    cnt = np.zeros((n_items + 1, k), dtype=np.float32)
    for it in range(1, n_items + 1):
        c = trans.get(it)
        if c:
            top = c.most_common(k)
            nbr[it, :len(top)] = [x for x, _ in top]
            cnt[it, :len(top)] = [v for _, v in top]
    return nbr, cnt


def content_graph(emb, k=20, device="cpu", chunk=2048):
    """Top-k cosine neighbours of every row of emb (N+1, d); row 0 is padding."""
    import torch

    N = emb.shape[0]
    raw = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32)).to(device)
    x = torch.nn.functional.normalize(raw, dim=1)
    valid = torch.linalg.norm(raw, dim=1) > 1e-6
    valid[0] = False  # the pad item is never a neighbour
    nmask = ~valid
    nbr = np.zeros((N, k), dtype=np.int64)
    cosw = np.zeros((N, k), dtype=np.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        sim = x[s:e] @ x.t()
        sim[:, nmask] = -1e9
        idx = torch.arange(s, e, device=device)
        sim[torch.arange(e - s, device=device), idx] = -1e9  # exclude self
        tk = sim.topk(k, dim=1)
        nbr[s:e] = tk.indices.cpu().numpy()
        cosw[s:e] = tk.values.clamp_min(0.0).cpu().numpy()
    return nbr, cosw, valid.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed_dir", required=True, help="directory with splits.json, id_maps.json, vlm_emb.npy")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--window", type=int, default=5, help="successor window (paper: 5)")
    ap.add_argument("--channel", type=int, default=2, help="feature channel for the content graph: 0 text, 1 image, 2 fused")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda:N for the content graph")
    ap.add_argument("--skip_successor", action="store_true")
    ap.add_argument("--skip_content", action="store_true")
    a = ap.parse_args()
    d = Path(a.processed_dir)

    if not a.skip_successor:
        with open(d / "splits.json") as f:
            splits = json.load(f)
        with open(d / "id_maps.json") as f:
            n_items = len(json.load(f)["item2id"])
        nbr, cnt = successor_graph(splits, n_items, a.k, a.window)
        stem = d / f"trans_neighbors_k{a.k}_window{a.window}"
        np.save(f"{stem}.npy", nbr)
        np.save(f"{stem}_count.npy", cnt)
        print(f"[successor] {stem}.npy shape={nbr.shape} items_with_successors={int((nbr[:, 0] > 0).sum())}")

    if not a.skip_content:
        vlm = np.load(d / "vlm_emb.npy").astype(np.float32)  # (N+1, 3, d)
        nbr, cosw, valid = content_graph(vlm[:, a.channel, :], a.k, a.device)
        stem = d / f"vlm_neighbors_k{a.k}_ch{a.channel}"
        np.save(f"{stem}.npy", nbr)
        np.save(f"{stem}_cos.npy", cosw)
        print(f"[content] {stem}.npy shape={nbr.shape} valid={int(valid.sum())}/{len(valid)} "
              f"mean top1 cos={float(cosw[valid, 0].mean()):.3f}")


if __name__ == "__main__":
    main()
