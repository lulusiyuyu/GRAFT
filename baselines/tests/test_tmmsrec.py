"""CPU, data-free tests for the TMMSRec adapter."""
import importlib.util
import math
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from baselines.adapters.tmmsrec import run_tmmsrec as T


def test_tie_group_widths_d64():
    x = torch.zeros(2, 3, 64)
    widths = [x[..., k::6].shape[-1] for k in range(6)]
    assert widths == [11, 11, 11, 11, 10, 10]
    tie = T.TIE(64).eval()
    out = tie(torch.randn(2, 3, 64), torch.ones(2, 3), torch.ones(2, 3), torch.ones(2, 3))
    assert out.shape == (2, 3, 64)


def _official_tie(d):
    """Re-statement of the official TIE.py formula (requires d % 6 == 0)."""
    theta = torch.exp(torch.arange(0, d, 6) * -(math.log(10000.0) / d))

    def f(x, t_d, t_m, t_h):
        cd, sd = torch.cos(t_d.unsqueeze(-1) * theta), torch.sin(t_d.unsqueeze(-1) * theta)
        cm, sm = torch.cos(t_m.unsqueeze(-1) * theta), torch.sin(t_m.unsqueeze(-1) * theta)
        ch, sh = torch.cos(t_h.unsqueeze(-1) * theta), torch.sin(t_h.unsqueeze(-1) * theta)
        x1, x2, x3, x4, x5, x6 = (x[..., k::6] for k in range(6))
        return torch.cat([x1 * cd + x2 * sd, x2 * cd - x1 * sd, x3 * cm + x4 * sm, x4 * cm - x3 * sm,
                          x5 * ch + x6 * sh, x6 * ch - x5 * sh], -1)
    return f


@pytest.mark.parametrize("d", [6, 60, 96])
def test_tie_equals_official_formula_when_divisible(d):
    torch.manual_seed(0)
    x = torch.randn(2, 5, d)
    t = [torch.randint(1, 31, (2, 5)).float() for _ in range(3)]
    ours = T.TIE(d).eval()(x, *t)
    assert torch.allclose(ours, _official_tie(d)(x, *t), atol=1e-6)


def test_tie_matches_upstream_file_if_fetched():
    from baselines.adapters.common import REPO_ROOT
    path = REPO_ROOT / "baselines" / "upstream" / "TMMSRec" / "TIE.py"
    if not path.exists():
        pytest.skip("upstream TMMSRec not fetched")
    spec = importlib.util.spec_from_file_location("tmmsrec_official_tie", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(1)
    x = torch.randn(2, 4, 60)
    t = [torch.randint(1, 31, (2, 4)).float() for _ in range(3)]
    official = mod.TIE(60, "cpu").eval()
    assert torch.allclose(T.TIE(60).eval()(x, *t), official(x, *t), atol=1e-6)


def test_ymd_matches_utc_datetime_and_padding():
    ts = np.array([0, 1388534400, 1406073600, 951782400])
    d, m, y = T.ymd(ts, ordinal=False)
    assert (d[0], m[0], y[0]) == (0, 0, 0)
    for k in range(1, len(ts)):
        dt = datetime.fromtimestamp(int(ts[k]), tz=timezone.utc)
        assert (d[k], m[k], y[k]) == (dt.day, dt.month, dt.year)


def test_ordinal_positions_read_as_days():
    d, m, y = T.ymd(np.array([1, 2, 32]), ordinal=True)
    # k days after the epoch: 1970-01-02, 1970-01-03, 1970-02-02
    assert list(zip(d, m, y)) == [(2, 1, 1970), (3, 1, 1970), (2, 2, 1970)]


def test_left_pad():
    assert T.left_pad([1, 2, 3], 5).tolist() == [0, 0, 1, 2, 3]
    assert T.left_pad(list(range(1, 8)), 5).tolist() == [3, 4, 5, 6, 7]


def test_evaluate_strict_greater_rank():
    class Fixed(torch.nn.Module):
        def __init__(self, scores):
            super().__init__()
            self.s = scores

        def full_scores(self, x, t):
            return self.s[: x.shape[0]].clone()

    T.DEV = torch.device("cpu")
    scores = torch.tensor([[9.0, 1.0, 5.0, 5.0, 2.0],    # target 2 tied with item 3 -> rank 0 (strict greater)
                           [9.0, 3.0, 1.0, 2.0, 4.0]])   # target 1: item 4 higher -> rank 1; pad col 0 ignored
    block = (np.ones((2, 3), dtype=np.int64), np.zeros((2, 3, 3), dtype=np.int64), np.array([2, 1]))
    out, r = T.evaluate(Fixed(scores), block, bs=8, want_ranks=True)
    assert r.tolist() == [0, 1]
    assert out["users_with_tied_target_score"] == 1
    assert out["recall@5"] == 1.0
    assert out["ndcg@5"] == pytest.approx((1 + 1 / math.log2(3)) / 2)
