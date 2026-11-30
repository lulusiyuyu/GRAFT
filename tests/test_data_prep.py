"""CPU unit tests for data_prep/ and scripts/tables/make_datasets_table.py (no data needed)."""
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "tables"))

import _common  # noqa: E402
import amazon2014  # noqa: E402
import build_atomic  # noqa: E402
import build_graphs  # noqa: E402
import make_datasets_table  # noqa: E402
import make_newitem_splits  # noqa: E402
import make_random_graph  # noqa: E402


def test_interval_buckets():
    # first position 0; same-day gap 0 s -> bucket 1; 1 day = 86400 s -> 1 + floor(2*log2(86401)) = 33
    assert _common.interval_buckets([100, 100, 100 + 86400]) == [0, 1, 33]
    # negative gaps are clamped to 0, huge gaps to the last bucket (63)
    assert _common.interval_buckets([10, 5, 10 ** 30]) == [0, 1, 63]
    assert _common.interval_buckets([]) == []


def _toy_reviews():
    rows = []
    for u in range(6):            # 6 users x 6 items, every user rates every item -> 6-core
        for i in range(6):
            rows.append((f"U{u}", f"A{i}", 1000 + 10 * ((i + u) % 6), 5.0))
    rows.append(("U9", "A0", 5, 1.0))  # user with 1 interaction: removed by 5-core
    return pd.DataFrame.from_records(rows, columns=["user_id", "item_asin", "timestamp", "rating"])


def test_build_sequences_alignment_and_split():
    rev, user2id, item2id, seqs, ts, splits = amazon2014.build_sequences(_toy_reviews(), 5, 5, 4)
    assert "U9" not in user2id and len(user2id) == 6 and len(item2id) == 6
    assert set(user2id.values()) == set(range(1, 7))
    inv = {v: k for k, v in item2id.items()}
    for u, seq in seqs.items():
        assert len(seq) == 4                        # max_seq_len cut keeps the most recent
        assert ts[u] == sorted(ts[u])               # chronological
        # timestamps aligned with items: recompute each item's time from the raw frame
        uid = [k for k, v in user2id.items() if v == u][0]
        raw = rev[rev.user_id == uid].set_index("item_asin")["timestamp"]
        assert [int(raw[inv[i]]) for i in seq] == ts[u]
        assert splits[u]["train"] + [splits[u]["val"], splits[u]["test"]] == seq


def test_amazon2014_cli(tmp_path):
    rev = tmp_path / "reviews.json.gz"
    meta = tmp_path / "meta.json.gz"
    with gzip.open(rev, "wt") as f:
        for r in _toy_reviews().itertuples():
            f.write(json.dumps({"reviewerID": r.user_id, "asin": r.item_asin,
                                "unixReviewTime": r.timestamp, "overall": r.rating}) + "\n")
    with gzip.open(meta, "wt") as f:
        for i in range(6):
            f.write(repr({"asin": f"A{i}", "title": f"t{i}", "categories": [["Beauty", "Skin"]]}) + "\n")
    subprocess.run([sys.executable, os.path.join(ROOT, "data_prep", "amazon2014.py"), "--dataset", "toy",
                    "--reviews", str(rev), "--meta", str(meta), "--out", str(tmp_path)], check=True,
                   capture_output=True)
    d = tmp_path / "toy"
    seqs = json.load(open(d / "sequences.json"))
    tss = json.load(open(d / "timestamps.json"))
    assert seqs.keys() == tss.keys() and all(len(seqs[k]) == len(tss[k]) for k in seqs)
    m = pd.read_parquet(d / "item_meta.parquet")
    assert len(m) == 6 and m.category_main.iloc[0] == "Beauty > Skin"


def test_successor_graph():
    splits = {"1": {"train": [1, 2, 3, 2], "val": 4, "test": 5}, "2": {"train": [1, 2], "val": 3, "test": 4}}
    nbr, cnt = build_graphs.successor_graph(splits, n_items=5, k=3, window=2)
    # 1 -> 2 twice (u1 offset 1, u2), 1 -> 3 once; validation/test items never counted
    assert nbr[1].tolist() == [2, 3, 0] and cnt[1].tolist() == [2.0, 1.0, 0.0]
    assert nbr[2].tolist()[:1] == [3]          # 2 -> 3 (offset 1); 2 -> 2 is a repeat, skipped
    assert nbr[4].tolist() == [0, 0, 0] and nbr[0].tolist() == [0, 0, 0]


def test_content_graph_excludes_self_and_pad():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(8, 4)).astype(np.float32)
    emb[0] = 0
    emb[5] = 0                                  # an item without features is never a neighbour
    nbr, cos, valid = build_graphs.content_graph(emb, k=3, chunk=3)
    for i in range(1, 8):
        assert i not in nbr[i] and 0 not in nbr[i] and 5 not in nbr[i]
        assert np.all(np.diff(cos[i]) <= 1e-6) and np.all(cos[i] >= 0)
    assert not valid[0] and not valid[5]


def test_random_neighbors():
    a = make_random_graph.random_neighbors(50, k=20, seed=20261001)
    b = make_random_graph.random_neighbors(50, k=20, seed=20261001)
    assert np.array_equal(a, b) and a.dtype == np.int64
    assert (a[0] == 0).all()
    for i in range(1, 50):
        assert len(set(a[i])) == 20 and i not in a[i] and a[i].min() >= 1 and a[i].max() <= 49


def test_build_inter_files_and_table(tmp_path):
    seqs = {"1": [1, 2, 3, 4, 5], "2": [2, 3, 4, 5, 6, 7]}
    ts = {"1": [0, 1, 2, 3, 4], "2": [0, 0, 1, 1, 2, 3]}
    out = tmp_path / "toy"
    out.mkdir()
    counts = build_atomic.build_inter_files(seqs, ts, str(out), "toy", max_len=3)
    assert counts == {"train": 2 + 3, "valid": 2, "test": 2}
    test = open(out / "toy.test.inter").read().splitlines()
    assert test[0] == _common.INTER_HEADER
    assert test[1].split("\t") == ["1", "2 3 4", "0 3 3", "5", "4"]   # history cut to the last 3
    s = make_datasets_table.dataset_stats(str(tmp_path), "toy")
    assert s["users"] == 2 and s["items"] == 7 and s["interactions"] == 4 + 4


def test_remap_and_reindex():
    our2rb = np.array([-1, 3, 1, 2])            # our id 1 -> rb 3, ...
    rb2our = np.array([0, 2, 3, 1])
    nbr = np.array([[0, 0], [2, 3], [1, 0], [1, 2]])
    assert build_atomic.reindex_rows(nbr, rb2our).tolist() == [[0, 0], [1, 0], [1, 2], [2, 3]]
    assert build_atomic.remap_neighbor_ids(np.array([[0, 1, 2, 3, 7]]), our2rb).tolist() == [[0, 3, 1, 2, 0]]


def test_restrict_neighbors_drops_untrained():
    trained = np.array([False, True, False, True, True])
    nbr = np.array([[0, 0, 0], [2, 3, 4], [1, 3, 0], [2, 2, 1], [3, 1, 2]])
    cos = np.ones_like(nbr, dtype=np.float32)
    rn, rc = make_newitem_splits.restrict_neighbors(nbr, cos, trained, k=3)
    assert rn[1].tolist() == [3, 4, 0] and rn[3].tolist() == [1, 0, 0]
    assert rc[1].tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("cuda_env", [None, "2"])
def test_extract_device_pinning(monkeypatch, cuda_env):
    import extract_qwen3vl

    requested = "cuda" + ":1"                      # a GPU index as test data only
    monkeypatch.setattr(sys, "argv", ["x", "--device", requested])
    if cuda_env is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert extract_qwen3vl._pin_device_before_torch() == "cuda"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_env)
        assert extract_qwen3vl._pin_device_before_torch() == requested
        assert os.environ["CUDA_VISIBLE_DEVICES"] == cuda_env
    assert extract_qwen3vl.build_text_payload({"title": "T", "brand": "", "description_text": "x" * 900}) == \
        "Title: T\nDescription: " + "x" * 500
