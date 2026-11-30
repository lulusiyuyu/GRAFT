"""Tiny synthetic catalogue + batch, and a builder for the released model (CPU)."""
import os
import warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

N_ITEMS = 61          # includes the pad row 0
MAX_LEN = 12
D_VLM = 16
BATCH = 24


class Cfg(dict):
    """dict that, like a RecBole Config, returns None for missing keys."""

    def __missing__(self, key):
        return None


class FakeDataset:
    """What GRAFT reads from a RecBole dataset: num(item_id), inter_feat[item_id], file_size_list."""

    def __init__(self, n_items, train_targets, n_valid=5, n_test=5, rng=None):
        self._n = n_items
        rng = rng or np.random.default_rng(0)
        tail = rng.integers(1, n_items, size=n_valid + n_test)
        self.inter_feat = {"item_id": torch.from_numpy(np.concatenate([train_targets, tail]).astype(np.int64))}
        self.file_size_list = [len(train_targets), n_valid, n_test]

    def num(self, field):
        return self._n


def base_recbole_keys():
    return {
        "USER_ID_FIELD": "user_id", "ITEM_ID_FIELD": "item_id", "LIST_SUFFIX": "_list",
        "ITEM_LIST_LENGTH_FIELD": "item_length", "NEG_PREFIX": "neg_", "MAX_ITEM_LIST_LENGTH": MAX_LEN,
        "device": torch.device("cpu"), "n_layers": 2, "n_heads": 2, "hidden_size": 16, "inner_size": 64,
        "hidden_dropout_prob": 0.3, "initializer_range": 0.02, "d_vlm": D_VLM, "loss_type": "CE",
        "INTERVAL_SEQ_FIELD": "interval_list", "time_gate_dim": 8, "time_n_buckets": 64,
    }


def make_feature_dir(path, seed=0, public_names=False):
    """Write the frozen content table and both graphs (research file names by default)."""
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    N = N_ITEMS
    vlm = rng.normal(size=(N, 3, D_VLM)).astype(np.float32)
    vlm[0] = 0.0
    nbr = np.zeros((N, 20), dtype=np.int64)
    cos = np.zeros((N, 20), dtype=np.float32)
    tn = np.zeros((N, 20), dtype=np.int64)
    tc = np.zeros((N, 20), dtype=np.float32)
    for i in range(1, N):
        cand = rng.permutation(np.setdiff1d(np.arange(1, N), [i]))[:20]
        nbr[i] = cand
        cos[i] = np.sort(rng.uniform(-0.1, 0.9, size=20))[::-1]
        if i % 7 != 0:                       # some items without successors
            k = int(rng.integers(1, 20))
            tn[i, :k] = rng.permutation(np.setdiff1d(np.arange(1, N), [i]))[:k]
            tc[i, :k] = np.sort(rng.integers(1, 30, size=k))[::-1]
    names = (("content_emb.npy", "succ_nbr.npy", "succ_cnt.npy", "content_nbr.npy", "content_cos.npy")
             if public_names else
             ("vlm_emb_recbole.npy", "trans_nbr_recbole.npy", "trans_cnt_recbole.npy",
              "vlm_nbr_recbole.npy", "vlm_cos_recbole.npy"))
    for name, arr in zip(names, (vlm, tn, tc, nbr, cos)):
        np.save(os.path.join(path, name), arr)
    return path


def make_dataset(seed=0):
    rng = np.random.default_rng(seed + 1)
    # skewed target frequencies so that the coldness gate is not flat
    p = 1.0 / np.arange(1, N_ITEMS) ** 0.9
    p /= p.sum()
    targets = rng.choice(np.arange(1, N_ITEMS), size=400, p=p)
    return FakeDataset(N_ITEMS, targets, rng=rng)


def make_batch(seed=0, batch=BATCH, with_future=False):
    from recbole.data.interaction import Interaction

    rng = np.random.default_rng(seed + 2)
    lens = rng.integers(1, MAX_LEN + 1, size=batch)
    lens[0] = MAX_LEN
    seq = np.zeros((batch, MAX_LEN), dtype=np.int64)
    iv = np.zeros((batch, MAX_LEN), dtype=np.float32)
    for b, L in enumerate(lens):
        seq[b, :L] = rng.integers(1, N_ITEMS, size=L)
        iv[b, 1:L] = rng.choice([1, 33, 40, 47, 50, 55], size=L - 1)   # day-resolution buckets
    data = {
        "item_id_list": torch.from_numpy(seq),
        "item_length": torch.from_numpy(lens.astype(np.int64)),
        "item_id": torch.from_numpy(rng.integers(1, N_ITEMS, size=batch).astype(np.int64)),
        "interval_list": torch.from_numpy(iv),
    }
    if with_future:
        fut = rng.integers(0, N_ITEMS, size=(batch, 2)).astype(np.int64)
        data["future_item_list"] = torch.from_numpy(fut)
    return Interaction(data)


def build(cls, keys, dataset, seed):
    cfg = Cfg(base_recbole_keys())
    cfg.update(keys)
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return cls(cfg, dataset)
