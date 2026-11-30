"""Helpers shared by the data-preparation scripts.

Nothing here touches a GPU. RecBole is only needed by the functions that load a
benchmark dataset to read its internal item-id mapping.
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import types

import numpy as np

INTER_HEADER = ("user_id:token\titem_id_list:token_seq\tinterval_list:float_seq\t"
                "item_id:token\ttimestamp:float")


def recbole_compat_shim():
    """Let recbole 1.2.0 import under numpy>=2 on an offline machine.

    recbole 1.2.0 uses removed numpy aliases (np.float_, np.int_, ...) and imports
    lightgbm/xgboost during model discovery even for models that do not need them.
    """
    for name, val in [
        ("float_", np.float64), ("float", np.float64),
        ("int_", np.int64), ("int", int),
        ("bool", bool), ("bool_", np.bool_),
        ("object", object), ("object_", np.object_),
        ("complex_", np.complex128),
        ("unicode_", np.str_), ("unicode", str),
        ("str_", np.str_),
        ("long", int),
        ("typeDict", np.sctypeDict if hasattr(np, "sctypeDict") else {}),
    ]:
        if not hasattr(np, name):
            setattr(np, name, val)
    for mod in ("lightgbm", "xgboost"):
        if mod not in sys.modules:
            sys.modules[mod] = types.ModuleType(mod)


def load_benchmark_dataset(dataset, data_root, max_len=50, with_item_file=False):
    """Load <data_root>/<dataset>/<dataset>.{train,valid,test}.inter through RecBole (CPU).

    The returned object exposes RecBole's token -> internal-id map, which is data
    dependent (first-seen order over the concatenated files), so it must be read
    after a real load rather than assumed.
    """
    recbole_compat_shim()
    from recbole.config import Config
    from recbole.data import create_dataset

    load_col = {"inter": ["user_id", "item_id_list", "interval_list", "item_id", "timestamp"]}
    if with_item_file:
        load_col["item"] = ["item_id"]
    config_dict = {
        "model": "SASRec",  # any SequentialRecommender gives a SequentialDataset
        "dataset": dataset,
        "data_path": str(data_root),
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": load_col,
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "TIME_FIELD": "timestamp",
        # item_id_list shares the item_id vocabulary, so items that only ever occur
        # in a history keep an id.
        "alias_of_item_id": ["item_id_list"],
        "MAX_ITEM_LIST_LENGTH": max_len,
        "eval_args": {"order": "TO", "mode": "full", "split": None, "group_by": None},
        "loss_type": "CE",
        "train_neg_sample_args": None,
        # the split is final: RecBole must not filter anything
        "user_inter_num_interval": "[0,inf)",
        "item_inter_num_interval": "[0,inf)",
        "val_interval": None,
        "unused_col": None,
        "use_gpu": False,
        "gpu_id": "",
    }
    config = Config(model="SASRec", dataset=dataset, config_dict=config_dict)
    return create_dataset(config)


def interval_buckets(ts_hist, time_n_buckets=64, time_scale=2.0):
    """Per-position time-interval bucket of a chronological timestamp list (Eq. 5).

    bucket[0] = 0 (first interaction of the window, no previous gap); for j >= 1,
    dt = max(ts[j] - ts[j-1], 0) seconds and
    bucket[j] = 1 + clamp(floor(time_scale * log2(dt + 1)), 0, time_n_buckets - 2).
    RecBole right-pads the list with 0, which is also the "no previous gap" bucket.
    """
    L = len(ts_hist)
    out = [0] * L
    for j in range(1, L):
        dt = max(int(ts_hist[j]) - int(ts_hist[j - 1]), 0)
        b = int(math.floor(time_scale * math.log2(dt + 1.0)))
        b = min(max(b, 0), time_n_buckets - 2)
        out[j] = 1 + b
    return out


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def link_or_copy(src, dst, copy=False):
    """Create dst pointing at src with a relative symlink (or a copy when copy=True)."""
    if os.path.lexists(dst):
        os.remove(dst)
    if copy:
        import shutil

        shutil.copyfile(src, dst)
    else:
        os.symlink(os.path.relpath(src, os.path.dirname(os.path.abspath(dst))), dst)
