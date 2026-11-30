"""CPU tests: graph-free export, Phi folding, checkpoint loading, LR schedule, lazy registration."""
import os
import sys
import warnings

import pytest
import torch

from synthetic import Cfg, base_recbole_keys, build, make_batch, make_dataset, make_feature_dir
from test_model_equivalence import FULL


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from graft.model import GRAFT

    fdir = make_feature_dir(str(tmp_path_factory.mktemp("feat")))
    keys = {**FULL, "feature_dir": fdir, "data_path": "/some/machine/path/dataset/beauty"}
    model = build(GRAFT, keys, make_dataset(), 3)
    # one optimizer step so the weights are not at their initial values
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    torch.manual_seed(0)
    model.calculate_loss(make_batch(1)).backward()
    opt.step()
    cfg = Cfg(base_recbole_keys())
    cfg.update(keys)
    return model.eval(), cfg


def _scores(model, batch):
    with torch.no_grad():
        return model.full_sort_predict(batch)


def test_raw_export_is_bit_identical_and_graph_free(trained):
    from graft.model import TRAINING_ONLY_BUFFERS
    from graft.serving import FORMAT, load_serving_model, serving_state_dict

    model, cfg = trained
    state, sconf = serving_state_dict(model.state_dict(), cfg, fold=False)
    assert not set(TRAINING_ONLY_BUFFERS) & set(state)
    serv = load_serving_model({"format": FORMAT, "config": sconf, "state_dict": state})
    for name in TRAINING_ONLY_BUFFERS:
        assert getattr(serv, name).numel() == 0
    batch = make_batch(11)
    assert torch.equal(_scores(model, batch), _scores(serv, batch))
    assert not any("/" in str(v) for v in sconf.values() if isinstance(v, str))


def test_folded_export_matches(trained):
    from graft.serving import FORMAT, load_serving_model, serving_state_dict

    model, cfg = trained
    state, sconf = serving_state_dict(model.state_dict(), cfg, fold=True)
    assert "vlm_bank" not in state and not any(k.startswith("proj_") for k in state)
    assert state["vlm_projected_bank"].shape == (61, 16)
    serv = load_serving_model({"format": FORMAT, "config": sconf, "state_dict": state})
    batch = make_batch(12)
    a, b = _scores(model, batch), _scores(serv, batch)
    assert (a - b).abs().max() < 1e-5
    assert torch.equal(a.topk(10).indices, b.topk(10).indices)
    with torch.no_grad():
        assert torch.equal(serv._vlm_item_matrix(), model._vlm_item_matrix())


def test_export_file_round_trip(trained, tmp_path):
    from graft.serving import export_serving, load_serving_model

    model, cfg = trained
    ck = tmp_path / "ck.pth"
    torch.save({"config": dict(cfg), "state_dict": model.state_dict(), "epoch": 1}, ck)
    art = export_serving(str(ck), str(tmp_path / "serve.pth"))
    assert art["metadata"]["source_checkpoint"] == "ck.pth" and art["metadata"]["folded"]
    serv = load_serving_model(str(tmp_path / "serve.pth"))
    batch = make_batch(13)
    assert (_scores(model, batch) - _scores(serv, batch)).abs().max() < 1e-5


def test_load_checkpoint_resolves_research_class_path(tmp_path):
    """Research checkpoints pickle config['model_class'] = model.graft.GRAFT."""
    import types

    from graft.compat import load_checkpoint
    from graft.model import GRAFT

    pkg, mod = types.ModuleType("model"), types.ModuleType("model.graft")
    Old = type("GRAFT", (), {"__module__": "model.graft"})
    mod.GRAFT, pkg.graft = Old, mod
    sys.modules.update({"model": pkg, "model.graft": mod})
    try:
        torch.save({"config": {"model_class": Old}, "state_dict": {}}, tmp_path / "old.pth")
    finally:
        del sys.modules["model"], sys.modules["model.graft"]
    with pytest.raises(ModuleNotFoundError):
        torch.load(tmp_path / "old.pth", weights_only=False)
    assert load_checkpoint(tmp_path / "old.pth")["config"]["model_class"] is GRAFT


def test_lr_schedule():
    from graft.trainer import cosine_with_warmup

    f = cosine_with_warmup(1000, 10000)
    assert f(0) == 1 / 1000 and f(999) == 1.0
    assert f(1000) == 1.0 and abs(f(5500) - 0.5) < 1e-12 and f(10000) == 0.0 and f(20000) == 0.0


def test_run_registers_only_graft_and_expands_includes(tmp_path):
    before = {m for m in sys.modules if m.startswith("baselines")}   # other test files may import baselines
    import run

    run.register("GRAFT")
    assert {m for m in sys.modules if m.startswith("baselines")} == before
    from recbole.utils import get_model, get_trainer

    from graft.model import GRAFT
    from graft.trainer import GraftTrainer

    assert get_model("GRAFT") is GRAFT
    import recbole.quick_start.quick_start as qs
    assert qs.get_trainer(None, "GRAFT") is GraftTrainer
    assert get_trainer is not None
    with pytest.raises(SystemExit, match="fetch.sh"):
        run.register("SGP4SR")

    (tmp_path / "a.yaml").write_text("x: 1\ny: 1\n")
    (tmp_path / "b.yaml").write_text("include: a.yaml\ny: 2\n")
    (tmp_path / "c.yaml").write_text("include: [b.yaml, a.yaml]\nz: 3\n")
    files = run.expand_config_files([str(tmp_path / "c.yaml")])
    assert [os.path.basename(f) for f in files] == ["a.yaml", "b.yaml", "c.yaml"]
    assert run.load_merged_config([str(tmp_path / "c.yaml")]) == {"x": 1, "y": 2, "z": 3}
