"""Category / tag multi-hot labels used by the attribute losses of HM4SR and ATHWE.

Both tables are returned in OUR item-id order (row r = our item id r, row 0 = padding,
all zero). Callers re-index them to the internal item ids of the RecBole dataset they
run on (see `reindex_rows`).

Amazon:    the top-C entries of `category_main` in item_meta.parquet, split on '>' / '|'.
MicroLens: the top-100 `item_tags` of the official MicroLens-1M item_feature.parquet,
           mapped to our item ids through id_maps.json["item2id"].
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def split_categories(category_main) -> list[str]:
    """'Beauty > Skin Care|Face' -> ['Beauty', 'Skin Care', 'Face'] (empty -> [])."""
    cm = category_main or ""
    return [c.strip() for c in str(cm).replace(">", "|").split("|") if c.strip()]


def multi_hot(item_labels: dict, n_items: int, vocab: list) -> np.ndarray:
    """(n_items + 1, len(vocab)) float32; labels outside `vocab` are ignored."""
    col = {c: i for i, c in enumerate(vocab)}
    out = np.zeros((n_items + 1, max(len(vocab), 1)), dtype=np.float32)
    for iid, labels in item_labels.items():
        for c in labels:
            j = col.get(c)
            if j is not None:
                out[int(iid), j] = 1.0
    return out


def top_vocab(item_labels: dict, k: int) -> list:
    counts = Counter()
    for labels in item_labels.values():
        counts.update(labels)
    return [c for c, _ in counts.most_common(k)]


def amazon_categories(item_meta_parquet, n_items: int, topc: int = 100) -> np.ndarray:
    import pandas as pd

    meta = pd.read_parquet(item_meta_parquet)
    labels, counts = {}, Counter()
    # Counter insertion order follows the item_meta row order, which fixes ties in
    # most_common exactly as in the runs reported in the paper.
    for r in meta.itertuples(index=False):
        cats = split_categories(getattr(r, "category_main", "") or "")
        labels[int(r.item_id)] = cats
        counts.update(cats)
    vocab = [c for c, _ in counts.most_common(topc)]
    return multi_hot(labels, n_items, vocab)


def microlens_tags(item_feature_parquet, item2id: dict, n_items: int, topk: int = 100) -> np.ndarray:
    """item2id maps the original MicroLens item id (string) to our item id."""
    import pandas as pd

    original = {int(v) for v in item2id}
    meta = pd.read_parquet(item_feature_parquet, columns=["item_id", "item_tags"])
    meta = meta[meta["item_id"].isin(original)]
    if len(meta) != len(original):
        raise RuntimeError(f"MicroLens metadata covers {len(meta)}/{len(original)} items")
    labels, counts = {}, Counter()
    for r in meta.itertuples(index=False):
        tags = [int(t) for t in r.item_tags] if r.item_tags is not None else []
        labels[int(item2id[str(int(r.item_id))])] = tags
        counts.update(tags)
    vocab = [t for t, _ in counts.most_common(topk)]
    return multi_hot(labels, n_items, vocab)


def reindex_rows(table_our_order: np.ndarray, internal_tokens) -> np.ndarray:
    """Rows in RecBole internal-id order: out[i] = table[int(token_i)], out[0] = 0.

    `internal_tokens` is dataset.field2id_token[item field]; token 0 is '[PAD]' and the
    other tokens are our item ids as strings.
    """
    tokens = list(internal_tokens)
    if tokens[0] != "[PAD]":
        raise ValueError("internal token 0 must be [PAD]")
    order = np.array([0] + [int(t) for t in tokens[1:]], dtype=np.int64)
    out = np.ascontiguousarray(table_our_order[order])
    out[0] = 0.0
    return out
