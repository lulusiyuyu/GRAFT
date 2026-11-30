"""Import the RecBole fork bundled with an HM4SR-family repository (HM4SR, ATHWE).

Both repositories ship their own copy of RecBole next to `recbole_model/`. It must
shadow the pip `recbole` package, so this module puts the checkout first on sys.path
before anything imports recbole, exactly as the paper runs did (they were started from
inside the repository). It also restores the three numpy aliases the fork needs under
numpy>=2 and stubs lightgbm/xgboost, which recbole imports during model discovery.
"""
from __future__ import annotations

import sys
import types

from baselines.adapters.common import upstream_dir


def use_fork(repo: str):
    """Put baselines/upstream/<repo> first on sys.path; returns the checkout path."""
    import numpy as np

    for name, val in (("float_", np.float64), ("complex_", np.complex128), ("unicode_", np.str_)):
        if not hasattr(np, name):
            setattr(np, name, val)
    for mod in ("lightgbm", "xgboost"):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    root = upstream_dir(repo)
    loaded = sys.modules.get("recbole")
    if loaded is not None and not str(getattr(loaded, "__file__", "")).startswith(str(root)):
        raise RuntimeError(f"pip recbole was imported before the {repo} fork; import this module first")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def gpu_config(device: str | None) -> dict:
    """RecBole's Config overwrites CUDA_VISIBLE_DEVICES with `gpu_id`; pass the user's own
    selection through so the job stays on the card chosen outside the program."""
    import os

    if device == "cpu":
        return {"gpu_id": "", "use_gpu": False, "device": "cpu"}
    return {"gpu_id": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}


def checkpoint_encoders(encoders):
    """Activation checkpointing of Transformer encoders (non-reentrant; the RNG state is
    replayed, so dropout masks, outputs and gradients equal those of the plain forward).
    Only trades compute for memory."""
    from torch.utils.checkpoint import checkpoint

    for enc in encoders:
        fwd = enc.forward
        enc.forward = (lambda f: (lambda *x, **k: checkpoint(f, *x, use_reentrant=False, **k)))(fwd)
