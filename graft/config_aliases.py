# -*- coding: utf-8 -*-
"""Public configuration names for GRAFT and backward compatibility with the research keys.

The release uses the names of the paper (Section 4, Table "tab:hparams"). The research code
used shorter internal names; every one of them is still accepted, mapped to its public name,
and reported once through a ``FutureWarning``. A config that sets an old key and its public
name to *different* values raises :class:`ConfigAliasError`.

Public name               research key(s)                paper symbol / meaning
------------------------  -----------------------------  -------------------------------------------
two_stream                multi_tower                    ID + content stream scoring (Eq. 8)
time_moe_experts          moe_experts                    experts of the time-gated FFN (Eqs. 5-7); 1 = plain FFN
succ_weight               dsucc_eps                      lambda_succ (Eq. 21)
succ_temp                 dsucc_temp                     T (Eq. 18)
succ_k                    dsucc_k                        k, successor support (Eq. 18)
succ_gate_c               dsucc_gate_c                   optional coldness gate on L_succ; 0 = ungated (all runs)
label_smooth_eps          gls_eps                        epsilon, donated label mass (Eq. 13)
label_smooth_k            gls_k                          m, content neighbours (Eqs. 11, 13)
gate_c                    (gls_gate_c == vtr_gate_c)     c of the coldness gate (Eq. 10)
label_smooth_gate_c       gls_gate_c                     per-operation override of c (inverted-gate / -Gate rows)
attract_gate_c            vtr_gate_c                     per-operation override of c
attract_weight            vtr_weight                     lambda_attr (Eq. 21)
attract_temp              vtr_temp                       tau (Eq. 15)
attract_num_neg           vtr_n_neg                      R negatives (Eq. 15)
attract_stop_grad         vtr_asym                       stop-gradient on positive/negatives (Eq. 15)
attract_gated             vtr_gated                      weight l_i by g_i (Eq. 15); false = uniform
anchor_alpha              anchor_init + anchor_init_alpha alpha (Eq. 12); 0 = off
anchor_channel            anchor_init_channel            content channel for Eq. 12 (2 = fused)
placement_control_weight  succ_attr_weight               placement control of Sec. RQ2 (behavior graph in the ID table)

The draft spellings of the release audit (``succ_temperature``, ``succ_topk``, ``ls_mass``,
``ls_neighbors``, ``ls_gate_c``, ``attr_weight``, ``attr_temperature``, ``attr_num_negatives``,
``attr_stop_gradient``, ``attr_gated``, ``attr_gate_c``) are accepted as aliases too.

Keys of research branches that are not part of the release must be absent or at their neutral
value (e.g. ``history_readout: last``, ``vtr_k: 1``, ``pop_score_alpha: 0``); any other value
raises, because silently ignoring it would train a different model than the one requested.
Keys that the research configs carried but the model never read (``attn_dropout_prob``,
``layer_norm_eps``, ``hidden_act``, ``vtr_nbr_k``, ``vtr_channel`` and the parameters of the
removed branches) are dropped with a note. Attention dropout always equals
``hidden_dropout_prob``; ``attn_dropout_prob`` has never had an effect.

The checkpoint ``state_dict`` names are unchanged, so research checkpoints load with
``strict=True``.
"""

import warnings
from collections.abc import Mapping

__all__ = [
    "ConfigAliasError",
    "RENAMED_KEYS",
    "PUBLIC_DEFAULTS",
    "canonicalize",
    "resolve_model_hparams",
    "to_research_keys",
]


class ConfigAliasError(ValueError):
    """Raised for conflicting old/new keys or for a removed research branch that is switched on."""


# old key -> public key (one-to-one renames)
RENAMED_KEYS = {
    # behavior graph: successor distillation (Eqs. 17-19)
    "dsucc_eps": "succ_weight",
    "dsucc_temp": "succ_temp",
    "dsucc_k": "succ_k",
    "dsucc_gate_c": "succ_gate_c",
    # content graph: coldness-gated label smoothing (Eqs. 13-14)
    "gls_eps": "label_smooth_eps",
    "gls_k": "label_smooth_k",
    "gls_gate_c": "label_smooth_gate_c",
    # content graph: asymmetric contrastive attraction (Eq. 15)
    "vtr_weight": "attract_weight",
    "vtr_temp": "attract_temp",
    "vtr_n_neg": "attract_num_neg",
    "vtr_asym": "attract_stop_grad",
    "vtr_gated": "attract_gated",
    "vtr_gate_c": "attract_gate_c",
    # content graph: anchor initialization (Eq. 12)
    "anchor_init_channel": "anchor_channel",
    # backbone
    "multi_tower": "two_stream",
    "moe_experts": "time_moe_experts",
    # placement control (Section RQ2)
    "succ_attr_weight": "placement_control_weight",
    # spellings of the release-audit draft (2026-11-01, Sec. 1.4)
    "succ_temperature": "succ_temp",
    "succ_topk": "succ_k",
    "ls_mass": "label_smooth_eps",
    "ls_neighbors": "label_smooth_k",
    "ls_gate_c": "label_smooth_gate_c",
    "attr_weight": "attract_weight",
    "attr_temperature": "attract_temp",
    "attr_num_negatives": "attract_num_neg",
    "attr_stop_gradient": "attract_stop_grad",
    "attr_gated": "attract_gated",
    "attr_gate_c": "attract_gate_c",
    "time_moe": "time_moe_experts",
}

# public key -> default (the "off" / neutral value; base.yaml sets the paper values)
PUBLIC_DEFAULTS = {
    "two_stream": False,
    "focal_gamma": 0.0,
    "time_moe_experts": 1,
    "time_gate_dim": 64,
    "time_n_buckets": 64,
    "emb_dropout": None,            # None -> hidden_dropout_prob (input-stream dropout, Eq. 3)
    "d_vlm": 256,
    "succ_weight": 0.0,
    "succ_temp": 1.0,
    "succ_k": 10,
    "succ_gate_c": 0.0,
    "label_smooth_eps": 0.0,
    "label_smooth_k": 3,
    "gate_c": 2.0,
    "label_smooth_gate_c": None,    # None -> gate_c
    "attract_gate_c": None,         # None -> gate_c
    "attract_weight": 0.0,
    "attract_temp": 0.2,
    "attract_num_neg": 64,
    "attract_stop_grad": True,
    "attract_gated": True,
    "anchor_alpha": 0.0,
    "anchor_channel": 2,
    "placement_control_weight": 0.0,
    "heldout_mask_file": None,
    "serving_mode": False,
    "serving_feature_mode": "raw",
}

# research branches removed from the release: key -> the only accepted (neutral) value
FIXED_KEYS = {
    "vtr_k": 1,                     # positive = nearest content neighbour n(i) (Eq. 15)
    "vtr_pos_mode": "vlm",
    "moe_gate_src": "time",         # the MoE gate is the time-gap bucket (Eq. 6)
    "vlm_score_weight": 1.0,
    "vlm_text_weight": 1.0,
    "vlm_image_weight": 1.0,
    "vlm_video_weight": 1.0,
    "vlm_dynamic_gate": False,
    "pop_score_alpha": 0.0,
    "history_readout": "last",      # fixed setting
    "history_readout_reliability_complement": False,
    "unified_evidence_weight": 0.0,
    "vtr_reliability_mode": "none",
    "future_predict_weight": 0.0,   # future-ID auxiliary is disabled
    "future_content_weight": 0.0,
    "loss_type": "CE",
}

# keys that were present in research configs but never changed the model
IGNORED_KEYS = {
    "attn_dropout_prob": "attention dropout always equals hidden_dropout_prob",
    "layer_norm_eps": "LayerNorms use the PyTorch default eps (1e-5)",
    "hidden_act": "the FFN and input MLP always use GELU",
    "vtr_nbr_k": "the content graph width is the width of the content_nbr file",
    "vtr_channel": "the content graph is built offline from the fused channel",
    "history_readout_interests": "history_readout branch removed",
    "history_readout_dropout": "history_readout branch removed",
    "history_readout_temperature": "history_readout branch removed",
    "history_readout_towers": "history_readout branch removed",
    "history_readout_gate_hidden": "history_readout branch removed",
    "history_readout_gate_init": "history_readout branch removed",
    "unified_evidence_topk": "unified_evidence branch removed",
    "unified_evidence_temperature": "unified_evidence branch removed",
    "unified_evidence_exclude_recent": "unified_evidence branch removed",
    "unified_evidence_sources": "unified_evidence branch removed",
    "vtr_agreement_center": "vtr_reliability branch removed",
    "vtr_agreement_sharpness": "vtr_reliability branch removed",
    "vtr_item_reliability_floor": "vtr_reliability branch removed",
    "future_horizons": "future-ID auxiliary removed",
    "future_alignment_threshold": "future-ID auxiliary removed",
}

_ANCHOR_OLD = ("anchor_init", "anchor_init_alpha")
_GATE_OVERRIDES = ("label_smooth_gate_c", "attract_gate_c")


def _same(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _items(config):
    """Accept a RecBole ``Config`` (uses ``final_config_dict``) or any mapping."""
    if hasattr(config, "final_config_dict"):
        return dict(config.final_config_dict)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"expected a mapping or a RecBole Config, got {type(config).__name__}")


def _is_neutral(key, value):
    if value is None or (key in ("history_readout", "vtr_reliability_mode") and value == ""):
        return True
    return _same(value, FIXED_KEYS[key])


def canonicalize(config, warn=True):
    """Return a copy of ``config`` with every research key replaced by its public name.

    Non-GRAFT keys (RecBole, dataset, trainer) pass through unchanged. Raises
    :class:`ConfigAliasError` on a conflict or on a removed branch set to a non-neutral value.
    """
    src = _items(config)
    out = {}
    notes = []
    origin = {}   # public key -> the source key it came from

    def put(new, value, source):
        if new in out and not _same(out[new], value):
            raise ConfigAliasError(
                f"conflicting values for '{new}': {origin[new]}={out[new]!r} vs {source}={value!r}"
            )
        if new not in out:
            out[new] = value
            origin[new] = source

    # public keys first (so that conflicts are reported against them)
    for key, value in src.items():
        if key in RENAMED_KEYS or key in FIXED_KEYS or key in IGNORED_KEYS or key in _ANCHOR_OLD:
            continue
        out[key] = value
        origin[key] = key

    for key, value in src.items():
        if key in RENAMED_KEYS:
            if value is None:       # RecBole's "~" / unset
                continue
            put(RENAMED_KEYS[key], value, key)
            notes.append(f"'{key}' is deprecated, use '{RENAMED_KEYS[key]}'")
        elif key in FIXED_KEYS:
            if not _is_neutral(key, value):
                raise ConfigAliasError(
                    f"'{key}={value!r}' selects a research branch that is not part of the release "
                    f"(only {FIXED_KEYS[key]!r} is supported)"
                )
        elif key in IGNORED_KEYS:
            if value is not None:
                notes.append(f"'{key}' has no effect ({IGNORED_KEYS[key]}); dropped")

    # anchor_init (bool) + anchor_init_alpha -> anchor_alpha
    if any(k in src and src[k] is not None for k in _ANCHOR_OLD):
        enabled = bool(src.get("anchor_init")) if src.get("anchor_init") is not None else False
        alpha = src.get("anchor_init_alpha")
        alpha = float(alpha) if alpha is not None else 0.0
        put("anchor_alpha", alpha if enabled else 0.0, "anchor_init/anchor_init_alpha")
        notes.append("'anchor_init'/'anchor_init_alpha' are deprecated, use 'anchor_alpha' (0 = off)")

    # collapse equal per-operation gate constants into the single c of Eq. 10
    ls_c, at_c = out.get("label_smooth_gate_c"), out.get("attract_gate_c")
    if ls_c is not None and at_c is not None and _same(ls_c, at_c):
        if "gate_c" in out and out["gate_c"] is not None and not _same(out["gate_c"], ls_c):
            pass  # explicit gate_c differs: keep the overrides, they take precedence
        else:
            out["gate_c"] = ls_c
            origin.setdefault("gate_c", origin["label_smooth_gate_c"])
            del out["label_smooth_gate_c"], out["attract_gate_c"]
    for k in _GATE_OVERRIDES:
        if k in out and out[k] is not None and "gate_c" in out and _same(out[k], out["gate_c"]):
            del out[k]

    if warn and notes:
        warnings.warn("GRAFT config: " + "; ".join(sorted(set(notes))), FutureWarning, stacklevel=2)
    return out


def resolve_model_hparams(config, warn=True):
    """Canonicalize ``config`` and fill every GRAFT hyperparameter with its default.

    Returns a dict with all keys of :data:`PUBLIC_DEFAULTS`; ``label_smooth_gate_c`` and
    ``attract_gate_c`` are resolved to ``gate_c`` when not overridden.
    """
    canon = canonicalize(config, warn=warn)
    hp = {}
    for key, default in PUBLIC_DEFAULTS.items():
        value = canon.get(key)
        hp[key] = default if value is None else value
    for k in _GATE_OVERRIDES:
        if hp[k] is None:
            hp[k] = hp["gate_c"]
    return hp


# public key -> research key (for running the research code with a release config)
_INVERSE = {
    "succ_weight": "dsucc_eps", "succ_temp": "dsucc_temp", "succ_k": "dsucc_k",
    "succ_gate_c": "dsucc_gate_c", "label_smooth_eps": "gls_eps", "label_smooth_k": "gls_k",
    "label_smooth_gate_c": "gls_gate_c", "attract_weight": "vtr_weight", "attract_temp": "vtr_temp",
    "attract_num_neg": "vtr_n_neg", "attract_stop_grad": "vtr_asym", "attract_gated": "vtr_gated",
    "attract_gate_c": "vtr_gate_c", "anchor_channel": "anchor_init_channel",
    "two_stream": "multi_tower", "time_moe_experts": "moe_experts",
    "placement_control_weight": "succ_attr_weight",
}


def to_research_keys(config):
    """Inverse map: a release config -> the keys read by the research implementation."""
    canon = canonicalize(config, warn=False)
    out = {}
    gate_c = canon.pop("gate_c", None)
    for key, value in canon.items():
        if key == "anchor_alpha":
            out["anchor_init"] = value is not None and float(value) > 0
            out["anchor_init_alpha"] = 0.0 if value is None else float(value)
        else:
            out[_INVERSE.get(key, key)] = value
    if gate_c is not None:
        out.setdefault("gls_gate_c", gate_c)
        out.setdefault("vtr_gate_c", gate_c)
    return out
