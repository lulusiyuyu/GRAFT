# -*- coding: utf-8 -*-
"""Export a trained GRAFT checkpoint as a graph-free serving model (Algorithm 1, "Export").

Two artifacts are supported:

* ``raw``: every graph-derived buffer is removed (successor lists and counts, content neighbours
  and cosines, popularity). The frozen content table and the projections stay. Scores are
  bit-identical to the training checkpoint on the same device.
* ``folded`` (default): additionally the content table Phi of Eq. 2 is precomputed and the raw
  content table and the three projections are dropped. Phi is computed once for the whole catalogue,
  whereas the training model projects the gathered history rows inside each request; the two
  matrix products round differently, so logits agree to about 1e-6 (the research export measured
  at most 2.4e-6 over four datasets) and ranking metrics are unchanged.

The artifact is a plain ``torch.save`` dict ``{"format", "config", "state_dict", "metadata"}``
with public config names and no machine paths. Load it with :func:`load_serving_model`; no
dataset, graph or RecBole data pipeline is needed.

    python -m graft.serving --checkpoint saved/GRAFT-xxx.pth --out graft_beauty_serving.pth
"""

import argparse
import copy
import hashlib
import os

import torch

from graft.compat import apply_recbole_compat, load_checkpoint
from graft.config_aliases import canonicalize

__all__ = ["export_serving", "load_serving_model", "serving_state_dict", "FORMAT"]

FORMAT = "graft-serving-v1"
PROJECTIONS = ("proj_text.", "proj_image.", "proj_mm.")
# config keys a serving model needs (everything else is training / data-pipeline state)
_KEEP = (
    "model", "dataset", "USER_ID_FIELD", "ITEM_ID_FIELD", "LIST_SUFFIX", "ITEM_LIST_LENGTH_FIELD",
    "NEG_PREFIX", "MAX_ITEM_LIST_LENGTH", "INTERVAL_SEQ_FIELD", "n_layers", "n_heads", "hidden_size",
    "inner_size", "hidden_dropout_prob", "initializer_range", "seed",
)


class _Catalog:
    """Stands in for the RecBole dataset: GRAFT only needs the catalogue size in serving mode."""

    def __init__(self, n_items):
        self._n = int(n_items)

    def num(self, field):
        return self._n


class _Cfg(dict):
    def __missing__(self, key):
        return None


def _plain(value):
    return value is None or isinstance(value, (bool, int, float, str)) or (
        isinstance(value, (list, tuple)) and all(_plain(v) for v in value)
    ) or (isinstance(value, dict) and all(isinstance(k, str) and _plain(v) for k, v in value.items()))


def _serving_config(config, fold):
    src = dict(config.final_config_dict) if hasattr(config, "final_config_dict") else dict(config)
    canon = canonicalize(src, warn=False)
    from graft.config_aliases import PUBLIC_DEFAULTS

    out = {k: canon[k] for k in _KEEP if k in canon and _plain(canon[k])}
    out.update({k: canon[k] for k in PUBLIC_DEFAULTS if k in canon and _plain(canon[k])})
    out["serving_mode"] = True
    out["serving_feature_mode"] = "projected" if fold else "raw"
    out.pop("heldout_mask_file", None)   # training-only
    return out


def _build(config_dict, n_items, device="cpu"):
    apply_recbole_compat()
    from graft.model import GRAFT

    cfg = _Cfg(config_dict)
    cfg["device"] = torch.device(device)
    return GRAFT(cfg, _Catalog(n_items))


@torch.no_grad()
def serving_state_dict(state_dict, config, fold=True, device="cpu"):
    """Graph-free (and optionally Phi-folded) state dict + serving config."""
    from graft.model import TRAINING_ONLY_BUFFERS

    sconf = _serving_config(config, fold=False)
    raw_state = {k: v for k, v in state_dict.items() if k not in TRAINING_ONLY_BUFFERS}
    if not fold:
        return raw_state, sconf
    n_items = state_dict["item_embedding.weight"].shape[0]
    raw = _build(sconf, n_items, device)
    raw.load_state_dict(raw_state, strict=True)
    raw.eval()
    phi = raw._vlm_item_matrix().detach().to("cpu")            # Phi (Eq. 2)
    state = {k: v for k, v in raw_state.items() if k != "vlm_bank" and not k.startswith(PROJECTIONS)}
    state["vlm_projected_bank"] = phi
    return state, _serving_config(config, fold=True)


def export_serving(checkpoint_path, out_path, fold=True, device="cpu"):
    ck = load_checkpoint(checkpoint_path)
    state, sconf = serving_state_dict(ck["state_dict"], ck["config"], fold=fold, device=device)
    with open(checkpoint_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    removed = sorted(set(ck["state_dict"]) - set(state))
    artifact = {
        "format": FORMAT,
        "config": sconf,
        "state_dict": {k: v.detach().cpu() for k, v in state.items()},
        "metadata": {
            "source_checkpoint": os.path.basename(str(checkpoint_path)),
            "source_checkpoint_sha256": sha,
            "folded": bool(fold),
            "removed_state_keys": removed,
            "epoch": ck.get("epoch"),
        },
    }
    torch.save(artifact, out_path)
    return artifact


def load_serving_model(path_or_artifact, device="cpu"):
    """Rebuild the serving model from an export (strict state-dict load), in eval mode."""
    art = path_or_artifact
    if not isinstance(art, dict):
        art = torch.load(art, map_location="cpu", weights_only=False)
    if art.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} artifact")
    n_items = art["state_dict"]["item_embedding.weight"].shape[0]
    model = _build(copy.deepcopy(art["config"]), n_items, device)
    model.load_state_dict(art["state_dict"], strict=True)
    return model.to(device).eval()


def state_bytes(model):
    return int(sum(t.numel() * t.element_size() for t in model.state_dict().values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export a graph-free GRAFT serving model")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fold", action="store_true", help="keep the raw content table and projections")
    ap.add_argument("--device", default="cpu", help="device used to precompute Phi")
    a = ap.parse_args(argv)
    art = export_serving(a.checkpoint, a.out, fold=not a.no_fold, device=a.device)
    model = load_serving_model(art)
    print(f"wrote {a.out}: folded={art['metadata']['folded']} state={state_bytes(model) / 2**20:.1f} MiB "
          f"removed={art['metadata']['removed_state_keys']}")


if __name__ == "__main__":
    main()
