#!/usr/bin/env python3
"""Frozen item features with Qwen3-VL-Embedding-8B: vlm_emb.npy of shape (N+1, 3, d_emb).

  channel 0 (text):  "Title / Brand / Category / Description[:500]" of the item
  channel 1 (image): the product image; items without an image reuse their text vector
  channel 2 (fused): text and image in one input (text only when there is no image)
Each vector is the model's L2-normalized embedding cut to its first --d_emb (256)
dimensions; it is not re-normalized after the cut. Row 0 is the pad item (zeros).

Model: Qwen/Qwen3-VL-Embedding-8B, revision 2c4565515e0f265c6511776e7193b22c0968ddc7
(Apache-2.0, ~16 GB), run in fp16 with SDPA attention through the Qwen3VLEmbedder class
that ships in the model repository (scripts/qwen3_vl_embedding.py). The paper's features
were extracted on one RTX 3090 with --batch_size 4 (transformers 4.57.6, accelerate
1.12.0, qwen-vl-utils 0.0.14). Re-extraction is not guaranteed to be bit-identical
(fp16 kernels differ across GPUs, and image URLs have expired since); use the released
features and SHA256SUMS for exact reproduction.

Device: --device cuda:<index>. If CUDA_VISIBLE_DEVICES is unset, it is set to <index> before torch
is imported, so the embedder (which loads on the default "cuda" device) only sees that
GPU. If CUDA_VISIBLE_DEVICES is already set, --device is interpreted inside it.

Example:
  python data_prep/extract_qwen3vl.py --processed_dir data/processed/beauty2014 --device cuda
  # model location: --model_path <local snapshot dir>, or the HF cache under $HF_HOME
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-Embedding-8B"
REVISION = "2c4565515e0f265c6511776e7193b22c0968ddc7"


def _pin_device_before_torch():
    dev = "cuda"
    for i, a in enumerate(sys.argv):
        if a == "--device" and i + 1 < len(sys.argv):
            dev = sys.argv[i + 1]
        elif a.startswith("--device="):
            dev = a.split("=", 1)[1]
    if dev.startswith("cuda:") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = dev.split(":")[-1]
        return "cuda"                 # the only visible card
    return dev


def build_text_payload(row) -> str:
    title = row.get("title", "") or ""
    brand = row.get("brand", "") or ""
    cat = row.get("category_main", "") or ""
    desc = (row.get("description_text", "") or "")[:500]
    parts = []
    if title:
        parts.append(f"Title: {title}")
    if brand:
        parts.append(f"Brand: {brand}")
    if cat:
        parts.append(f"Category: {cat}")
    if desc:
        parts.append(f"Description: {desc}")
    return "\n".join(parts) or "(no metadata)"


def find_snapshot(model_path, hf_home, model_id=MODEL_ID, revision=REVISION) -> Path:
    if model_path:
        return Path(model_path)
    org, name = model_id.split("/")
    base = Path(hf_home) / "hub" / f"models--{org}--{name}" / "snapshots"
    if not base.exists():  # HF_HOME used directly as the cache dir
        base = Path(hf_home) / f"models--{org}--{name}" / "snapshots"
    pinned = base / revision
    if pinned.exists():
        return pinned
    snapshots = sorted(base.glob("*"))
    if not snapshots:
        raise FileNotFoundError(f"no snapshot of {model_id} under {base}; pass --model_path or download "
                                f"it with: huggingface-cli download {model_id} --revision {revision}")
    print(f"[warn] revision {revision} not found, using {snapshots[-1].name}", flush=True)
    return snapshots[-1]


def load_embedder_class(snapshot_dir: Path):
    script_path = snapshot_dir / "scripts" / "qwen3_vl_embedding.py"
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_module", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen3VLEmbedder


def main():
    effective_device = _pin_device_before_torch()

    import numpy as np
    import pandas as pd
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed_dir", required=True, help="directory with item_meta.parquet, id_maps.json, images/")
    ap.add_argument("--model_path", default=None, help="local snapshot directory of the model")
    ap.add_argument("--hf_home", default=os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
    ap.add_argument("--device", default="cuda", help="cuda (default device), cuda:<index>, or cpu")
    ap.add_argument("--d_emb", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--limit_items", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: <processed_dir>/vlm_emb.npy")
    ap.add_argument("--skip_image", action="store_true", help="text only (debugging)")
    args = ap.parse_args()

    proc = Path(args.processed_dir)
    meta = pd.read_parquet(proc / "item_meta.parquet")
    with open(proc / "id_maps.json") as f:
        n_items = len(json.load(f)["item2id"])
    print(f"[items] {n_items} total, {len(meta)} with metadata", flush=True)
    if args.limit_items:
        meta = meta.head(args.limit_items).copy()

    image_dir = proc / "images"
    if not image_dir.exists():
        print(f"[warn] no image dir at {image_dir}; the image channel falls back to text", flush=True)

    snap = find_snapshot(args.model_path, args.hf_home)
    print(f"[snapshot] {snap}", flush=True)
    Qwen3VLEmbedder = load_embedder_class(snap)
    if not torch.cuda.is_available():
        effective_device = "cpu"
    print(f"[load] {MODEL_ID} on {effective_device}", flush=True)
    embedder = Qwen3VLEmbedder(model_name_or_path=str(snap), max_length=2048,
                               torch_dtype=torch.float16, attn_implementation="sdpa")
    embedder.model = embedder.model.to(effective_device).eval()

    def encode_batch(inputs):
        """inputs: list of {text?, image?}; returns (B, d_emb) float32."""
        with torch.no_grad():
            emb = embedder.process(inputs, normalize=True)
        return emb[:, : args.d_emb].float().cpu().numpy().astype(np.float32)

    texts = [build_text_payload(r) for _, r in meta.iterrows()]
    asins = meta["asin"].tolist()
    item_ids = meta["item_id"].astype(int).tolist()
    image_paths = []
    for a in asins:
        p = image_dir / f"{a}.jpg"
        ok = (not args.skip_image) and p.exists() and p.stat().st_size > 1024
        image_paths.append(str(p) if ok else None)
    n_with_img = sum(p is not None for p in image_paths)
    print(f"[images] {n_with_img}/{len(meta)} items have an image", flush=True)

    # channel 0: text
    text_embs = np.concatenate([encode_batch([{"text": t} for t in texts[i:i + args.batch_size]])
                                for i in range(0, len(texts), args.batch_size)], axis=0)
    print("[encode] channel 0 (text) done", flush=True)

    # channel 1: image, text vector where there is no image
    image_embs = text_embs.copy()
    valid_idx = [i for i, p in enumerate(image_paths) if p is not None]
    for i in range(0, len(valid_idx), args.batch_size):
        chunk_idx = valid_idx[i:i + args.batch_size]
        try:
            e = encode_batch([{"image": image_paths[j]} for j in chunk_idx])
        except Exception as ex:  # keep the run alive on a corrupt image; zero-filled as in the paper run
            print(f"  WARN: image batch {i} failed: {type(ex).__name__}: {ex}", flush=True)
            e = np.zeros((len(chunk_idx), args.d_emb), dtype=np.float32)
        image_embs[chunk_idx] = e
    print(f"[encode] channel 1 (image) done; text fallback for {len(meta) - len(valid_idx)} items", flush=True)

    # channel 2: text and image together
    mm_inputs = [{"text": texts[i], "image": image_paths[i]} if image_paths[i] else {"text": texts[i]}
                 for i in range(len(meta))]
    mm_embs = np.zeros_like(text_embs)
    for i in range(0, len(mm_inputs), args.batch_size):
        chunk = mm_inputs[i:i + args.batch_size]
        try:
            e = encode_batch(chunk)
        except Exception as ex:
            print(f"  WARN: fused batch {i} failed: {type(ex).__name__}: {ex}", flush=True)
            e = text_embs[i:i + args.batch_size]
        mm_embs[i:i + len(chunk)] = e
    print("[encode] channel 2 (fused) done", flush=True)

    out = np.zeros((n_items + 1, 3, args.d_emb), dtype=np.float32)
    for k, item_id in enumerate(item_ids):
        if 0 < item_id <= n_items:
            out[item_id] = (text_embs[k], image_embs[k], mm_embs[k])
    target = Path(args.out or (proc / "vlm_emb.npy"))
    np.save(target, out)
    print(f"[save] {target} shape={out.shape} n_with_img={n_with_img}", flush=True)


if __name__ == "__main__":
    main()
