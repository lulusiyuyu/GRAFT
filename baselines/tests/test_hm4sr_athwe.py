"""Data-free CPU tests for the HM4SR / ATHWE adapters and the time-stamped atomic files."""
import gzip
import json
import math

import numpy as np
import pytest

from baselines.adapters.hm4sr import categories, collect, prepare
from baselines.adapters.time_atomic import build as time_atomic


def test_split_categories():
    assert categories.split_categories("Beauty > Skin Care|Face ") == ["Beauty", "Skin Care", "Face"]
    assert categories.split_categories(None) == []
    assert categories.split_categories("") == []


def test_multi_hot_and_top_vocab():
    labels = {1: ["a", "b"], 2: ["b"], 3: ["c"]}
    vocab = categories.top_vocab(labels, 2)
    assert vocab == ["b", "a"]  # b twice; a/c tie broken by first occurrence
    t = categories.multi_hot(labels, 3, vocab)
    assert t.shape == (4, 2) and t.dtype == np.float32
    assert t[0].sum() == 0 and t[1].tolist() == [1, 1] and t[2].tolist() == [1, 0] and t[3].sum() == 0


def test_reindex_rows_internal_order():
    table = np.arange(4 * 2, dtype=np.float32).reshape(4, 2) + 1  # row r = our item r
    tokens = ["[PAD]", "3", "1", "2"]  # internal id i -> our id tokens[i]
    out = categories.reindex_rows(table, tokens)
    assert out[0].tolist() == [0, 0]
    assert np.array_equal(out[1:], table[[3, 1, 2]])
    with pytest.raises(ValueError):
        categories.reindex_rows(table, ["1", "2"])


def test_amazon_rows_dedup_and_filter(tmp_path):
    reviews = [
        {"reviewerID": "u1", "asin": "a", "unixReviewTime": 100},
        {"reviewerID": "u1", "asin": "a", "unixReviewTime": 200},  # duplicate (user, item): dropped
        {"reviewerID": "u2", "asin": "b", "unixReviewTime": 50},
        {"reviewerID": "u3", "asin": "a", "unixReviewTime": 60},  # user outside the id map
        {"reviewerID": "u2", "asin": "z", "unixReviewTime": 70},  # item outside the id map
    ]
    p = tmp_path / "r.json.gz"
    with gzip.open(p, "wt") as f:
        for r in reviews:
            f.write(json.dumps(r) + "\n")
        f.write("{not json\n")
    rows = prepare.amazon_rows(p, {"u1": 1, "u2": 2}, {"a": 1, "b": 2})
    assert rows == [(1, 1, 100), (2, 2, 50)]


def test_microlens_rows_are_ordinal():
    assert prepare.microlens_rows({"10": [5, 6], "2": [7]}) == [(2, 7, 1), (10, 5, 1), (10, 6, 2)]


def test_time_pickles(tmp_path):
    p = tmp_path / "x.inter"
    prepare.write_inter(p, [(1, 1, 86400 * 3), (1, 2, 86400 * 3 + 7), (2, 3, 86400 * 5), (1, 3, 86400 * 4)])
    interval, minmax = prepare.time_pickles(p)
    # user 1 sorted: 3d, 3d+7s, 4d -> gaps 7 and 86393; user 2 has no gap
    assert interval == pytest.approx(math.log2(86393 + 1))
    assert minmax == (3, 5)


def test_time_atomic_rows_and_format():
    seqs = {"2": [7, 8, 9, 10], "1": [1, 2, 3]}
    tss = {"2": [10, 20, 30, 40], "1": [5, 6, 7]}
    rows = time_atomic.build_rows(seqs, tss)
    assert rows["train"] == [("2", [7], [10], 8, 20)]  # user 1 (n=3) has no training prefix
    assert rows["valid"] == [("1", [1], [5], 2, 6), ("2", [7, 8], [10, 20], 9, 30)]
    assert rows["test"][1] == ("2", [7, 8, 9], [10, 20, 30], 10, 40)
    assert time_atomic.format_row(rows["test"][1]) == "2\t7 8 9\t10 20 30\t10\t40\n"
    assert time_atomic.fmt_ts(1.5) == "1.5" and time_atomic.fmt_ts(3.0) == "3"
    long = list(range(1, 60))
    assert time_atomic.clip(long) == long[-50:]


def test_time_atomic_check_against_shared(tmp_path):
    rows = [("1", [1, 2], [5, 6], 3, 7)]
    f = tmp_path / "s.inter"
    f.write_text("\t".join(time_atomic.SHARED_HEADER) + "\n1\t1 2\t0 0\t3\t7.0\n")
    time_atomic.check_against_shared(f, rows)
    f.write_text("\t".join(time_atomic.SHARED_HEADER) + "\n1\t1 2\t0 0\t4\t7.0\n")
    with pytest.raises(AssertionError):
        time_atomic.check_against_shared(f, rows)


def test_metrics_from_ranks():
    m = collect.metrics_from_ranks(np.array([0, 9, 10]))
    assert m["recall@10"] == pytest.approx(2 / 3)
    assert m["ndcg@10"] == pytest.approx((1 + 1 / math.log2(11)) / 3)
    assert m["mrr@10"] == pytest.approx((1 + 0.1) / 3)
    mean, std = collect.mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0 and std == pytest.approx(1.0)


def test_athwe_pad_to_max_len():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    seq = torch.tensor([[3, 4, 0]])
    padded = F.pad(seq, (0, 50 - seq.shape[1]))
    assert padded.shape == (1, 50) and padded[0, :3].tolist() == [3, 4, 0] and padded[0, 3:].sum() == 0


def test_checkpoint_encoders_is_numerically_identical():
    torch = pytest.importorskip("torch")
    from baselines.adapters.hm4sr.upstream import checkpoint_encoders

    def make():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 8))

    x = torch.randn(4, 8)
    plain, ck = make(), make()
    checkpoint_encoders([ck])
    outs = []
    for m in (plain, ck):
        torch.manual_seed(1)
        y = m(x).sum()
        y.backward()
        outs.append((y.detach(), [p.grad.clone() for p in m.parameters()]))
    assert torch.equal(outs[0][0], outs[1][0])
    assert all(torch.equal(a, b) for a, b in zip(outs[0][1], outs[1][1]))


def test_write_summary(tmp_path):
    import json as _json
    from baselines.adapters.hm4sr.train import write_summary

    write_summary(tmp_path, "HM4SR", "beauty", 42,
                  {"valid": {"ndcg@10": 0.06}, "test": {"recall@10": 0.08, "ndcg@10": 0.05, "mrr@10": 0.04},
                   "best_epoch": 3, "epochs_run": 5})
    d = _json.loads((tmp_path / "hm4sr_beauty_s42.json").read_text())
    assert d["model"] == "HM4SR" and d["dataset"] == "beauty" and d["seed"] == 42
    assert d["test"]["ndcg@10"] == 0.05 and d["valid"]["ndcg@10"] == 0.06
