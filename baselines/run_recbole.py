#!/usr/bin/env python3
"""Train and evaluate a RecBole-hosted baseline under the GRAFT protocol.

Covers the eleven baselines that run inside RecBole 1.2.0 with the stock Trainer:
  built-in:  GRU4Rec, NARM, SASRec, BERT4Rec, LightSANs
  ours:      MQSA_TED (GRAFT reimplementation)
  adapters:  UniSRec, TedRec, WEARec, DMMD4SR, SGP4SR (upstream code from baselines/fetch.sh)

Protocol (fixed by every config in configs/baselines/): the pre-split benchmark files
dataset/<ds>/<ds>.{train,valid,test}.inter, full-catalog softmax cross-entropy, full-rank
evaluation without history masking, validation NDCG@10 for early stopping and checkpoint
selection, test evaluated once with the selected checkpoint.

Usage (from the repository root):
  python -m baselines.run_recbole --config configs/baselines/sasrec_beauty.yaml --seed 42
  python -m baselines.run_recbole --config configs/baselines/sgp4sr_toys.yaml --seed 43 \
      --checkpoint_dir baselines/work/recbole/sgp4sr/toys/s43

The model and dataset are read from the `model:` and `dataset:` keys of the config. Pick
the GPU with CUDA_VISIBLE_DEVICES; without CUDA the run falls back to the CPU.
"""
from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import os
import sys
import types

from baselines.adapters.common import REPO_ROOT, recbole_compat_shim, resolve, upstream_dir

BUILTIN = {"GRU4Rec", "NARM", "SASRec", "BERT4Rec", "LightSANs"}


def _inject(model_name, model_cls, source_file, dataset_cls=None):
    """Make `model_name` resolvable by RecBole's get_model (and create_dataset).

    get_model imports recbole.model.sequential_recommender.<name_lower> and reads the class
    of the same name, so a synthetic submodule with a real ModuleSpec is registered.
    create_dataset looks up getattr(recbole.data.dataset, '<Model>Dataset').
    """
    import recbole.data.dataset as dsmod
    import recbole.model.sequential_recommender as seqmod

    name_lower = model_name.lower()
    mod_path = f"recbole.model.sequential_recommender.{name_lower}"
    shim = types.ModuleType(mod_path)
    setattr(shim, model_name, model_cls)
    shim.__spec__ = importlib.machinery.ModuleSpec(mod_path, loader=None)
    shim.__file__ = str(source_file)
    sys.modules[mod_path] = shim
    setattr(seqmod, name_lower, shim)
    setattr(seqmod, model_name, model_cls)
    if dataset_cls is not None:
        setattr(dsmod, f"{model_name}Dataset", dataset_cls)
    return model_cls


def _load_file(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def register_mqsa_ted():
    from baselines.adapters.mqsa_ted.mqsa_ted import MQSA_TED
    import baselines.adapters.mqsa_ted.mqsa_ted as src

    return _inject("MQSA_TED", MQSA_TED, src.__file__)


def register_unisrec():
    import baselines.adapters.unisrec.unisrec as src

    return _inject("UniSRec", src.UniSRec, src.__file__, src.UniSRecDataset)


def register_tedrec():
    """TedRec from the patched upstream checkout (baselines/patches/tedrec.patch)."""
    root = upstream_dir("TedRec")
    model = _load_file("tedrec_upstream", root / "tedrec.py")
    data = _load_file("tedrec_upstream_dataset", root / "data" / "dataset.py")
    return _inject("TedRec", model.TedRec, root / "tedrec.py", data.TedRecDataset)


def register_wearec():
    """The authors' WEARec module with the local runtime-length fixes."""

    source = upstream_dir("WEARec") / "recbole" / "model" / "sequential_recommender" / "wearec.py"
    parent = "graft_baselines"
    if parent not in sys.modules:
        pkg = types.ModuleType(parent)
        pkg.__path__ = []
        pkg.__spec__ = importlib.machinery.ModuleSpec(parent, loader=None, is_package=True)
        sys.modules[parent] = pkg
    upstream = _load_file(f"{parent}.wearec_official", source)
    setattr(sys.modules[parent], "wearec_official", upstream)
    return _inject("WEARec", upstream.WEARec, source)


def register_dmmd4sr():
    import baselines.adapters.dmmd4sr.dmmd4sr as src

    return _inject("DMMD4SR", src.DMMD4SR, src.__file__)


def register_sgp4sr():
    import baselines.adapters.sgp4sr.sgp4sr as src

    return _inject("SGP4SR", src.SGP4SR, src.__file__)


REGISTER = {
    "MQSA_TED": register_mqsa_ted,
    "UniSRec": register_unisrec,
    "TedRec": register_tedrec,
    "WEARec": register_wearec,
    "DMMD4SR": register_dmmd4sr,
    "SGP4SR": register_sgp4sr,
}
MODELS = sorted(BUILTIN | set(REGISTER))


def register(model_name):
    if model_name in REGISTER:
        REGISTER[model_name]()
    elif model_name not in BUILTIN:
        raise SystemExit(f"unknown baseline {model_name!r}; expected one of {MODELS}")


def device_overrides():
    """CPU-only host: RecBole 1.2.0 re-derives `device` from a non-empty default gpu_id
    and can end up with device='cuda'; empty gpu_id forces the CPU."""
    import torch

    if torch.cuda.is_available():
        return {}
    return {"use_gpu": False, "device": "cpu", "gpu_id": ""}


def read_model_dataset(config_path):
    import yaml

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh) or {}
    for key in ("model", "dataset"):
        if key not in cfg:
            raise SystemExit(f"{config_path}: missing `{key}:`")
    return cfg["model"], cfg["dataset"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/baselines/<model>_<dataset>.yaml")
    ap.add_argument("--seed", type=int, default=None, help="overrides `seed:` in the config")
    ap.add_argument("--dataset", default=None, help="overrides `dataset:` in the config")
    ap.add_argument("--data_path", default="dataset",
                    help="RecBole data root holding <dataset>/<dataset>.*.inter (default: dataset)")
    ap.add_argument("--checkpoint_dir", default=None,
                    help="default: baselines/work/recbole/<model>/<dataset>/s<seed>")
    ap.add_argument("--result_json", default=None,
                    help="default: baselines/work/results/<model>_<dataset>_s<seed>.json; 'none' to skip")
    ap.add_argument("--extra_config", nargs="*", default=[],
                    help="further YAML files applied after --config (e.g. a smoke-test override)")
    args = ap.parse_args(argv)

    config_path = resolve(args.config)
    model, dataset = read_model_dataset(config_path)
    dataset = args.dataset or dataset
    recbole_compat_shim()
    register(model)

    from recbole.quick_start import run_recbole

    config_dict = {"data_path": str(resolve(args.data_path))}
    if args.seed is not None:
        config_dict["seed"] = args.seed
    import yaml

    seed = args.seed if args.seed is not None else yaml.safe_load(open(config_path)).get("seed", 42)
    ckpt = args.checkpoint_dir or os.path.join(
        "baselines", "work", "recbole", model.lower(), dataset, f"s{seed}")
    config_dict["checkpoint_dir"] = str(resolve(ckpt))
    config_dict.update(device_overrides())
    # RecBole also parses `--key=value` from sys.argv; keep it from re-reading our flags.
    sys.argv = sys.argv[:1]
    files = [str(config_path)] + [str(resolve(p)) for p in args.extra_config]
    result = run_recbole(model=model, dataset=dataset, config_file_list=files,
                         config_dict=config_dict)
    if args.result_json != "none":
        write_result(args.result_json, model, dataset, seed, config_path, result)
    return result


def short_name(dataset):
    from baselines.adapters.common import DATASETS

    for short, v in DATASETS.items():
        if v["recbole"] == dataset and short in ("beauty", "toys", "games", "home", "microlens"):
            return short
    return dataset


def write_result(path, model, dataset, seed, config_path, result):
    """Uniform per-run summary read by baselines/collect_results.py."""
    import json

    short = short_name(dataset)
    path = path or os.path.join("baselines", "work", "results", f"{model.lower()}_{short}_s{seed}.json")
    out = resolve(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model, "dataset": short, "recbole_dataset": dataset, "seed": int(seed),
        "config": os.path.relpath(config_path, REPO_ROOT),
        "valid": {k: float(v) for k, v in dict(result["best_valid_result"]).items()},
        "test": {k: float(v) for k, v in dict(result["test_result"]).items()},
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"result -> {out}")


if __name__ == "__main__":
    os.chdir(REPO_ROOT)
    main()
