"""CPU unit tests for graft.config_aliases (no torch / RecBole needed)."""
import warnings

import pytest

from graft.config_aliases import (
    ConfigAliasError,
    PUBLIC_DEFAULTS,
    RENAMED_KEYS,
    canonicalize,
    resolve_model_hparams,
    to_research_keys,
)

# the stored config of the seed-42 Beauty main-table checkpoint (GRAFT keys only)
BEAUTY_RESEARCH = {
    "multi_tower": True, "focal_gamma": 3, "moe_experts": 2, "moe_gate_src": "time",
    "time_gate_dim": 64, "time_n_buckets": 64, "hidden_dropout_prob": 0.5,
    "attn_dropout_prob": 0.25, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
    "dsucc_eps": 0.3, "dsucc_temp": 0.2, "dsucc_k": 10, "dsucc_gate_c": 0.0,
    "gls_eps": 0.2, "gls_k": 3, "gls_gate_c": 2.0,
    "anchor_init": True, "anchor_init_alpha": 1.0, "anchor_init_channel": 2,
    "vtr_weight": 1.0, "vtr_k": 1, "vtr_nbr_k": 20, "vtr_channel": 2, "vtr_temp": 0.2,
    "vtr_gate_c": 2.0, "vtr_pos_mode": "vlm", "vtr_asym": True, "vtr_gated": True, "vtr_n_neg": 64,
    "history_readout": "last", "learning_rate": 0.0005,
}


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def test_beauty_checkpoint_config_maps_to_paper_names():
    c = _quiet(canonicalize, BEAUTY_RESEARCH)
    assert c["succ_weight"] == 0.3 and c["succ_temp"] == 0.2 and c["succ_k"] == 10
    assert c["label_smooth_eps"] == 0.2 and c["label_smooth_k"] == 3
    assert c["attract_weight"] == 1.0 and c["attract_num_neg"] == 64 and c["attract_temp"] == 0.2
    assert c["anchor_alpha"] == 1.0 and c["anchor_channel"] == 2
    assert c["gate_c"] == 2.0
    assert "label_smooth_gate_c" not in c and "attract_gate_c" not in c
    assert c["two_stream"] is True and c["time_moe_experts"] == 2
    # non-GRAFT keys pass through; ignored and fixed keys are dropped
    assert c["learning_rate"] == 0.0005 and c["hidden_dropout_prob"] == 0.5
    for k in ("attn_dropout_prob", "layer_norm_eps", "vtr_k", "vtr_pos_mode", "moe_gate_src",
              "history_readout", "anchor_init", "anchor_init_alpha", "dsucc_eps", "vtr_weight"):
        assert k not in c


def test_old_keys_warn():
    with pytest.warns(FutureWarning, match="dsucc_eps"):
        canonicalize({"dsucc_eps": 0.3})


def test_public_keys_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        canonicalize({"succ_weight": 0.3, "attract_weight": 1.0, "gate_c": 2.0, "anchor_alpha": 1.0})


def test_conflict_raises_and_equal_duplicate_is_fine():
    with pytest.raises(ConfigAliasError, match="succ_weight"):
        _quiet(canonicalize, {"dsucc_eps": 0.3, "succ_weight": 0.5})
    assert _quiet(canonicalize, {"dsucc_eps": 0.3, "succ_weight": 0.3})["succ_weight"] == 0.3
    with pytest.raises(ConfigAliasError):
        _quiet(canonicalize, {"vtr_weight": 1.0, "attr_weight": 2.0})
    with pytest.raises(ConfigAliasError, match="anchor_alpha"):
        _quiet(canonicalize, {"anchor_init": True, "anchor_init_alpha": 1.0, "anchor_alpha": 0.5})


def test_anchor_mapping():
    assert _quiet(canonicalize, {"anchor_init": False, "anchor_init_alpha": 1.0})["anchor_alpha"] == 0.0
    assert _quiet(canonicalize, {"anchor_init": True, "anchor_init_alpha": 0.5})["anchor_alpha"] == 0.5
    assert _quiet(canonicalize, {"anchor_init_alpha": 1.0})["anchor_alpha"] == 0.0  # research default off


def test_removed_branches_raise_unless_neutral():
    for key, bad in [("history_readout", "attn"), ("vtr_k", 3), ("vtr_pos_mode", "random"),
                     ("pop_score_alpha", 0.1), ("vlm_score_weight", 1.25), ("vlm_dynamic_gate", True),
                     ("unified_evidence_weight", 0.1), ("vtr_reliability_mode", "agreement"),
                     ("moe_gate_src", "vlm"), ("loss_type", "BPR"), ("future_predict_weight", 0.03)]:
        with pytest.raises(ConfigAliasError, match=key):
            _quiet(canonicalize, {key: bad})
    neutral = {"history_readout": "last", "vtr_k": 1, "pop_score_alpha": 0, "vlm_score_weight": 1,
               "vlm_text_weight": 1.0, "unified_evidence_weight": 0, "vtr_reliability_mode": None,
               "loss_type": "CE", "history_readout_reliability_complement": False}
    assert _quiet(canonicalize, neutral) == {}


def test_gate_overrides():
    # inverted gate: both research gates at -2 collapse to gate_c
    assert _quiet(canonicalize, {"gls_gate_c": -2.0, "vtr_gate_c": -2.0}) == {"gate_c": -2.0}
    # -Gate row: label smoothing c=0, attraction ungated (vtr_gate_c stays 2)
    c = _quiet(canonicalize, {"gls_gate_c": 0.0, "vtr_gate_c": 2.0, "vtr_gated": False})
    assert c == {"label_smooth_gate_c": 0.0, "attract_gate_c": 2.0, "attract_gated": False}
    hp = _quiet(resolve_model_hparams, {"gate_c": 2.0, "label_smooth_gate_c": 0.0})
    assert hp["label_smooth_gate_c"] == 0.0 and hp["attract_gate_c"] == 2.0
    hp = resolve_model_hparams({"gate_c": 1.0})
    assert hp["label_smooth_gate_c"] == 1.0 and hp["attract_gate_c"] == 1.0


def test_resolve_defaults_are_off():
    hp = resolve_model_hparams({})
    assert set(hp) == set(PUBLIC_DEFAULTS)
    assert hp["succ_weight"] == 0 and hp["label_smooth_eps"] == 0 and hp["attract_weight"] == 0
    assert hp["anchor_alpha"] == 0 and hp["two_stream"] is False and hp["time_moe_experts"] == 1
    assert hp["label_smooth_gate_c"] == 2.0 and hp["attract_gate_c"] == 2.0


def test_none_values_are_unset():
    hp = _quiet(resolve_model_hparams, {"dsucc_eps": None, "succ_k": None})
    assert hp["succ_weight"] == 0.0 and hp["succ_k"] == 10


def test_recbole_config_like_object():
    class FakeConfig:
        final_config_dict = {"dsucc_eps": 0.7}
    assert _quiet(canonicalize, FakeConfig())["succ_weight"] == 0.7


def test_round_trip_to_research_keys():
    public = _quiet(canonicalize, BEAUTY_RESEARCH)
    research = to_research_keys(public)
    for key in ("dsucc_eps", "dsucc_temp", "dsucc_k", "gls_eps", "gls_k", "vtr_weight", "vtr_temp",
                "vtr_n_neg", "vtr_asym", "vtr_gated", "multi_tower", "moe_experts",
                "anchor_init", "anchor_init_alpha", "anchor_init_channel", "focal_gamma"):
        assert research[key] == BEAUTY_RESEARCH[key], key
    assert research["gls_gate_c"] == 2.0 and research["vtr_gate_c"] == 2.0
    assert _quiet(canonicalize, research) == public


def test_every_rename_targets_a_public_key():
    assert set(RENAMED_KEYS.values()) <= set(PUBLIC_DEFAULTS)
