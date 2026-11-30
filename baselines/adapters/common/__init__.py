"""Shared helpers for the baseline adapters.

Every adapter is run from the repository root and takes all locations as
arguments; nothing here hard-codes a machine path or a GPU index.

Locations (all relative to the repository root unless an absolute path is given):
  dataset/<name>/            RecBole atomic files and *_recbole.npy (data_prep/build_atomic.py)
  data/processed/<name>/     preprocessed sequences, timestamps, item_meta, vlm_emb.npy
  baselines/upstream/<Repo>/ upstream checkouts created by baselines/fetch.sh
  baselines/work/<model>/    adapter outputs (features, checkpoints, results); git-ignored

The upstream root can be moved with the environment variable GRAFT_UPSTREAM_DIR.
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Short dataset names used in configs/baselines/<model>_<short>.yaml -> RecBole dataset name
# (directory under dataset/) and preprocessed directory (under data/processed/).
DATASETS = {
    "beauty": {"recbole": "beauty", "processed": "beauty2014"},
    "toys": {"recbole": "toys2014", "processed": "toys2014"},
    "games": {"recbole": "games2014", "processed": "games2014"},
    "home": {"recbole": "home2014", "processed": "home2014"},
    "microlens": {"recbole": "microlens100k", "processed": "microlens100k"},
}
# Accept the RecBole names as aliases too.
for _short, _v in list(DATASETS.items()):
    DATASETS.setdefault(_v["recbole"], _v)


def recbole_name(dataset: str) -> str:
    return DATASETS[dataset]["recbole"]


def processed_name(dataset: str) -> str:
    return DATASETS[dataset]["processed"]


def resolve(path) -> Path:
    """Resolve a path given on the command line or in a config against the repository root."""
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else (REPO_ROOT / p)


def upstream_dir(repo: str) -> Path:
    """Checkout of an upstream baseline repository (see baselines/fetch.sh)."""
    root = os.environ.get("GRAFT_UPSTREAM_DIR")
    base = Path(root) if root else REPO_ROOT / "baselines" / "upstream"
    path = base / repo
    if not path.is_dir():
        raise FileNotFoundError(
            f"upstream checkout {path} not found; run `bash baselines/fetch.sh {repo}` first"
        )
    return path


def recbole_compat_shim():
    """Let recbole 1.2.0 import under numpy>=2 on an offline machine.

    recbole 1.2.0 uses numpy aliases removed in numpy 2 and imports lightgbm/xgboost
    during model discovery even for models that do not use them.
    """
    import numpy as np

    for name, val in [
        ("float_", np.float64), ("float", np.float64),
        ("int_", np.int64), ("int", int),
        ("bool", bool), ("bool_", np.bool_),
        ("object", object), ("object_", np.object_),
        ("complex_", np.complex128),
        ("unicode_", np.str_), ("unicode", str),
        ("str_", np.str_), ("string_", np.bytes_),
        ("long", int),
        ("bool8", np.bool_), ("int0", np.intp), ("uint0", np.uintp),
        ("float96", np.longdouble), ("float128", np.longdouble),
        ("typeDict", np.sctypeDict if hasattr(np, "sctypeDict") else {}),
        ("sctypeNA", {}), ("typeNA", {}),
    ]:
        if not hasattr(np, name):
            setattr(np, name, val)
    for mod in ("lightgbm", "xgboost"):
        if mod not in sys.modules:
            stub = types.ModuleType(mod)
            stub.Booster = object
            stub.DMatrix = object
            stub.Dataset = object
            sys.modules[mod] = stub


def config_parser(description: str) -> argparse.ArgumentParser:
    """ArgumentParser with a `--config` option whose YAML keys become argument defaults.

    Usage in an adapter:
        ap = config_parser(__doc__)
        ap.add_argument("--dataset", ...)
        args = parse_with_config(ap)
    Command-line flags override the YAML. Unknown YAML keys are an error, so a typo in a
    config cannot silently fall back to a default.
    """
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None,
                    help="YAML file (e.g. configs/baselines/<model>_<dataset>.yaml); "
                         "its keys are argument names and set the defaults")
    return ap


def parse_with_config(ap: argparse.ArgumentParser, argv=None):
    import yaml

    # read --config alone first: a full parse_known_args would already fail on
    # required arguments that the config is about to supply
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config", default=None)
    pre, _ = _pre.parse_known_args(argv)
    if pre.config:
        with open(resolve(pre.config)) as fh:
            cfg = yaml.safe_load(fh) or {}
        known = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            ap.error(f"{pre.config}: unknown keys {unknown}")
        # required arguments supplied by the config are no longer required on the CLI
        for a in ap._actions:
            if a.dest in cfg:
                a.required = False
        ap.set_defaults(**cfg)
    return ap.parse_args(argv)


def pick_device(device: str | None):
    """'auto' (default) -> first visible CUDA device, else CPU. Select the physical GPU
    with CUDA_VISIBLE_DEVICES, never with an index in code or config."""
    import torch

    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def limit_gpu_memory(mem_frac, device):
    """Optional per-process memory cap (used on shared GPUs; off by default)."""
    import torch

    if mem_frac and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(mem_frac), device.index or 0)
