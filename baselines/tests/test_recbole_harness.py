"""CPU tests for the RecBole-hosted baselines (no real data: a synthetic dataset)."""
import glob
import os

import numpy as np
import pytest
import yaml

from baselines.adapters.common import REPO_ROOT, recbole_compat_shim
from baselines.tests.synthetic import write_dataset

recbole_compat_shim()
from baselines import run_recbole  # noqa: E402

CONFIGS = sorted(glob.glob(str(REPO_ROOT / "configs" / "baselines" / "*.yaml")))
UPSTREAM_OF = {"TedRec": "TedRec", "WEARec": "WEARec", "DMMD4SR": "DMMD4SR", "SGP4SR": "SGP4SR"}


def _model_of(path):
    with open(path) as fh:
        return (yaml.safe_load(fh) or {}).get("model")


def _have_upstream(model):
    repo = UPSTREAM_OF.get(model)
    if repo is None:
        return True
    root = os.environ.get("GRAFT_UPSTREAM_DIR") or str(REPO_ROOT / "baselines" / "upstream")
    return os.path.isdir(os.path.join(root, repo))


HARNESS = [p for p in CONFIGS if _model_of(p) in run_recbole.MODELS]


def test_every_harness_model_has_five_configs():
    by_model = {}
    for p in HARNESS:
        by_model.setdefault(_model_of(p), []).append(p)
    assert sorted(by_model) == run_recbole.MODELS
    assert all(len(v) == 5 for v in by_model.values()), {k: len(v) for k, v in by_model.items()}


@pytest.mark.parametrize("path", HARNESS, ids=lambda p: os.path.basename(p))
def test_config_protocol(path):
    """The protocol invariants of the paper hold in every RecBole baseline config."""
    with open(path) as fh:
        c = yaml.safe_load(fh)
    assert c["benchmark_filename"] == ["train", "valid", "test"]
    assert c["eval_args"]["mode"] == "full"           # full ranking, no sampled negatives
    assert c["train_neg_sample_args"] is None and c["loss_type"] == "CE"  # full-catalog softmax CE
    assert c["valid_metric"] == "NDCG@10"
    assert c["MAX_ITEM_LIST_LENGTH"] == 50
    assert c["hidden_size"] == 64
    assert c["train_batch_size"] == 1024


@pytest.mark.parametrize("path", HARNESS, ids=lambda p: os.path.basename(p))
def test_config_resolves(path):
    model = _model_of(path)
    if not _have_upstream(model):
        pytest.skip(f"upstream for {model} not fetched")
    run_recbole.register(model)
    from recbole.config import Config

    with open(path) as fh:
        ds = yaml.safe_load(fh)["dataset"]
    c = Config(model=model, dataset=ds, config_file_list=[path],
               config_dict={"use_gpu": False, "gpu_id": "", "device": "cpu"})
    assert c["model"] == model


SMOKE = {"SASRec": "sasrec", "GRU4Rec": "gru4rec", "NARM": "narm", "BERT4Rec": "bert4rec",
         "LightSANs": "lightsans", "MQSA_TED": "mqsa_ted", "UniSRec": "unisrec", "TedRec": "tedrec",
         "WEARec": "wearec", "DMMD4SR": "dmmd4sr", "SGP4SR": "sgp4sr"}


@pytest.mark.parametrize("model", sorted(SMOKE))
def test_one_epoch_smoke(model, tmp_path, monkeypatch):
    if not _have_upstream(model):
        pytest.skip(f"upstream for {model} not fetched")
    write_dataset(str(tmp_path / "data"), "toy")
    monkeypatch.chdir(tmp_path)
    over = {"epochs": 1, "train_batch_size": 64, "eval_batch_size": 64, "show_progress": False,
            "topk": [5, 10]}  # the synthetic catalog is smaller than 50 items
    if model == "SGP4SR":
        over["means_k"] = 4
    if model == "DMMD4SR":
        from baselines.adapters.dmmd4sr import prepare_features
        monkeypatch.setattr("sys.argv", ["x", "toy", "--data_root", str(tmp_path / "data"),
                                         "--out_dir", str(tmp_path / "feat")])
        prepare_features.main()
        over["dmmd_feature_dir"] = str(tmp_path / "feat")
        over["dmmd_n_clusters"] = 4
    extra = tmp_path / "smoke.yaml"
    extra.write_text(yaml.safe_dump(over))
    res = run_recbole.main(["--config", str(REPO_ROOT / "configs" / "baselines" / f"{SMOKE[model]}_beauty.yaml"),
                            "--dataset", "toy", "--data_path", str(tmp_path / "data"),
                            "--checkpoint_dir", str(tmp_path / "ck"), "--extra_config", str(extra),
                            "--result_json", str(tmp_path / "r.json")])
    assert (tmp_path / "r.json").exists()
    assert "ndcg@10" in res["test_result"]
    assert 0.0 <= res["test_result"]["ndcg@10"] <= 1.0


def test_make_plm_feat_scatters_to_our_ids():
    from baselines.adapters.unisrec.make_plm_feat import build_feat

    vlm = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    rb2our = np.array([0, 3, 1, 2])
    feat = build_feat(vlm, rb2our)
    assert feat.shape == (4, 3)
    assert np.all(feat[0] == 0)
    for internal, our in enumerate(rb2our[1:], start=1):
        assert np.array_equal(feat[our], vlm[internal, 0])


def test_rank_rows_matches_definition():
    import torch

    from baselines.rank_dump_recbole import metrics_from_ranks, rank_rows

    scores = torch.tensor([[0.0, 5.0, 3.0, 9.0], [0.0, 1.0, 2.0, 3.0]])
    target = torch.tensor([2, 1])
    r = rank_rows(scores, target, k=3)
    assert r.tolist() == [3, 3]
    r = rank_rows(scores, torch.tensor([3, 0]), k=2)
    assert r.tolist() == [1, 0]
    m = metrics_from_ranks([1, 0, 2, 11])
    assert abs(m["recall@10"] - 0.5) < 1e-12
    assert abs(m["mrr@10"] - (1 + 0.5) / 4) < 1e-12
