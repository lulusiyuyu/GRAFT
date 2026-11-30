"""CPU, data-free tests for the LLM-ESR adapter."""
import argparse
import sys

import numpy as np
import pytest
import torch

from baselines.adapters.llm_esr.prepare_data import l2norm, pca_coords, similar_users
from baselines.adapters.llm_esr.run_llmesr import build_argv, metrics_from_ranks


def test_metrics_from_ranks():
    m = metrics_from_ranks([0, 1, 10, 3])
    assert m["recall@10"] == pytest.approx(0.75)
    assert m["ndcg@10"] == pytest.approx((1 + 1 / np.log2(3) + 1 / np.log2(5)) / 4)
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 0.25) / 4)


def test_similar_users_excludes_self_and_sorts():
    rng = np.random.default_rng(0)
    u = l2norm(rng.normal(size=(30, 8)).astype(np.float32), axis=1)
    sim = similar_users(u, sim_k=5, chunk=7)
    full = u @ u.T
    for i, row in enumerate(sim):
        assert i not in row and len(row) == 5
        s = full[i, row]
        assert np.all(np.diff(s) <= 1e-6)
        others = np.delete(full[i], [i] + row)
        assert s.min() >= others.max() - 1e-6


def test_pca_coords_shape_and_centering():
    x = np.random.default_rng(1).normal(size=(50, 16)).astype(np.float32)
    c = pca_coords(x, 4)
    assert c.shape == (50, 4) and c.dtype == np.float32
    np.testing.assert_allclose(c.mean(0), 0, atol=1e-4)


def test_build_argv_paper_flags():
    a = argparse.Namespace(dataset="beauty", hidden_size=64, train_batch_size=1024, lr=0.001, max_len=50,
                           num_workers=8, num_train_epochs=200, seed=42, patience=20, user_sim_func="kd",
                           alpha=0.1, freeze=True, use_cross_att=True, causal=True, ce_loss=True,
                           test_only=False, device="cuda")
    argv = build_argv(a, "run")
    for flag in ("--full_rank", "--causal", "--ce_loss", "--freeze", "--use_cross_att", "--no_anomaly"):
        assert flag in argv
    assert "--no_cuda" not in argv and argv[argv.index("--gpu_id") + 1] == "0"


def test_patched_cross_attention_is_causal():
    from baselines.adapters.common import REPO_ROOT
    up = REPO_ROOT / "baselines" / "upstream" / "LLM-ESR"
    if not (up / "models" / "utils.py").exists():
        pytest.skip("upstream LLM-ESR not fetched")
    sys.path.insert(0, str(up))
    try:
        from models.utils import Multi_CrossAttention
    finally:
        sys.path.remove(str(up))
    import inspect
    if "causal" not in inspect.signature(Multi_CrossAttention.__init__).parameters:
        pytest.skip("llm_esr.patch not applied")
    torch.manual_seed(0)
    att = Multi_CrossAttention(8, 8, 2, causal=True).eval()
    log_seqs = torch.tensor([[3, 4, 5, 6, 7]])     # no padding (a fully padded query row attends uniformly)
    x, y = torch.randn(1, 5, 8), torch.randn(1, 5, 8)
    out1 = att(x, y, log_seqs)
    y2 = y.clone()
    y2[:, 3:] += 10.0                               # change only future keys/values
    out2 = att(x, y2, log_seqs)
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5)
    assert not torch.allclose(out1[:, 3:], out2[:, 3:])


def test_uniform_summary(tmp_path):
    import json
    from baselines.adapters.summary import write_summary
    p = write_summary("LLM-ESR", "toys2014", 43, {"ndcg@10": 0.05}, {"recall@10": 0.1, "ndcg@10": 0.04,
                      "mrr@10": 0.03}, str(tmp_path), best_epoch=7)
    assert p.name == "llm_esr_toys_s43.json"
    d = json.loads(p.read_text())
    assert d["model"] == "LLM-ESR" and d["dataset"] == "toys" and d["seed"] == 43 and d["best_epoch"] == 7
