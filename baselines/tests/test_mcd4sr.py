"""CPU, data-free tests for the MCD4SR adapter."""
import numpy as np
import pytest
import torch

from baselines.adapters.mcd4sr.evaluate import ranks_to_metrics, topk_rank
from baselines.adapters.mcd4sr.prepare_features import our_order


def test_feature_rows_follow_our_item_ids():
    rng = np.random.default_rng(0)
    n, d = 7, 4
    ours = rng.normal(size=(n + 1, 3, d)).astype(np.float32)      # row i = our item i, row 0 = PAD
    ours[0] = 0
    rb2our = np.concatenate([[0], rng.permutation(np.arange(1, n + 1))])   # RecBole id -> our id
    bank_recbole = np.zeros_like(ours)
    bank_recbole[np.arange(n + 1)] = ours[rb2our]                  # row r = RecBole id r
    out = our_order(bank_recbole, rb2our)
    assert out.shape == (n, 2, d)
    np.testing.assert_array_equal(out, ours[1:, :2])               # row k = our item k+1


def test_feature_rows_reject_non_permutation():
    with pytest.raises(AssertionError):
        our_order(np.zeros((4, 3, 2), np.float32), np.array([0, 1, 1, 2]))


def test_topk_rank_and_metrics():
    topk = torch.tensor([[5, 3, 9], [1, 2, 4], [7, 8, 0]])
    target = torch.tensor([3, 6, 7])
    r = topk_rank(topk, target)
    assert r.tolist() == [2, 0, 1]
    m = ranks_to_metrics(r.tolist())
    assert m["recall@10"] == pytest.approx(2 / 3)
    assert m["ndcg@10"] == pytest.approx((1 / np.log2(3) + 1) / 3)
    assert m["mrr@10"] == pytest.approx((0.5 + 1) / 3)


def _model_module():
    try:
        from baselines.adapters.mcd4sr import model
    except FileNotFoundError:
        pytest.skip("upstream MCD4SR not fetched")
    return model


def test_boolean_attention_mask():
    M = _model_module()
    q = torch.tensor([[True, True, False]])
    m = M.boolean_attention_mask(q, q, is_causal=True)[0, 0]
    expect = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    assert torch.equal(m, expect)
    assert M.boolean_attention_mask(q, q, is_causal=False)[0, 0, 0].tolist() == [True, True, False]


def test_eval_score_masking_default_keeps_history():
    M = _model_module()
    num_items = 4                                   # column 4 = MCD4SR's padding row
    scores = torch.arange(10.0).reshape(2, 5)
    hist = torch.tensor([[1, 2], [3, 0]])
    valid = torch.tensor([[True, True], [True, False]])
    plain = M.mask_eval_scores(scores, num_items)
    assert torch.isinf(plain[:, 4]).all() and torch.isfinite(plain[:, :4]).all()
    masked = M.mask_eval_scores(scores, num_items, hist, valid)
    assert torch.isinf(masked[0, [1, 2, 4]]).all() and torch.isfinite(masked[0, [0, 3]]).all()
    assert torch.isinf(masked[1, [3, 4]]).all() and torch.isfinite(masked[1, [0, 1, 2]]).all()
