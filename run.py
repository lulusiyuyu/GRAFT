# -*- coding: utf-8 -*-
"""Train and evaluate GRAFT (or a baseline) with RecBole 1.2.0 under full-rank leave-one-out.

    python run.py --config_files configs/beauty.yaml --seed 42
    python run.py --config_files configs/beauty.yaml,configs/ablations/no_succ.yaml --seed 43
    python run.py --config_files configs/beauty.yaml --seed 42 --skip_test    # validation only

A config file may name other files under ``include:`` (paths relative to it); they are loaded
first, so ``configs/beauty.yaml`` pulls in ``configs/base.yaml``. Later files override earlier
ones; ``--key=value`` arguments override all files (RecBole's command-line syntax).

Only the requested model is registered. GRAFT needs nothing beyond this repository; the
third-party baselines are imported on demand from ``baselines/`` (fetch them first with
``baselines/fetch.sh``). RecBole's built-in models (SASRec, BERT4Rec, GRU4Rec, ...) need nothing.
"""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# third-party baselines: model name -> "module:attribute" of a ``register()`` function provided by
# the baseline adapters (see baselines/README.md). Imported only when that model is requested.
EXTERNAL_MODELS = {
    "MQSA_TED": "baselines.adapters.mqsa_ted:register",
    "UniSRec": "baselines.adapters.unisrec:register",
    "TedRec": "baselines.adapters.tedrec:register",
    "WEARec": "baselines.adapters.wearec:register",
    "DMMD4SR": "baselines.adapters.dmmd4sr:register",
    "SGP4SR": "baselines.adapters.sgp4sr:register",
}


def expand_config_files(paths, _seen=None):
    """Resolve ``include:`` entries depth-first; returns absolute paths, each file once."""
    import yaml

    _seen = set() if _seen is None else _seen
    out = []
    for p in paths:
        p = os.path.abspath(p if os.path.isabs(p) or os.path.exists(p) else os.path.join(HERE, p))
        if p in _seen:
            continue
        _seen.add(p)
        with open(p) as f:
            data = yaml.safe_load(f) or {}
        inc = data.get("include") or []
        inc = [inc] if isinstance(inc, str) else list(inc)
        out += expand_config_files([os.path.join(os.path.dirname(p), i) for i in inc], _seen)
        out.append(p)
    return out


def load_merged_config(paths):
    """Plain-dict merge of the expanded files (later wins), as RecBole does; for tools and tests."""
    import yaml

    merged = {}
    for p in expand_config_files(paths):
        with open(p) as f:
            data = yaml.safe_load(f) or {}
        data.pop("include", None)
        merged.update(data)
    return merged


def register(model_name):
    """Register only what ``model_name`` needs. Returns True if GRAFT's trainer is used."""
    from graft.compat import apply_recbole_compat

    apply_recbole_compat()
    if model_name.upper() == "GRAFT":
        from graft.compat import register_graft
        from graft.trainer import register_graft_trainer

        register_graft()
        register_graft_trainer()
        return True
    target = EXTERNAL_MODELS.get(model_name)
    if target is not None:
        module, attr = target.split(":")
        try:
            fn = getattr(importlib.import_module(module), attr)
        except ImportError as e:
            raise SystemExit(
                f"{model_name} is a third-party baseline whose code is not bundled. "
                f"Run baselines/fetch.sh first (import of {module} failed: {e})."
            ) from e
        fn()
    return False


def run_validation_only(model, dataset, config_file_list, config_dict):
    """Train and select on validation; the test split is never evaluated."""
    from logging import getLogger

    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_logger, init_seed

    from graft.trainer import GraftTrainer

    config = Config(model=model, dataset=dataset, config_file_list=config_file_list, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info("validation-only run: test split will not be evaluated")
    logger.info(config)
    prepared = create_dataset(config)
    logger.info(prepared)
    train_data, valid_data, _test_data = data_preparation(config, prepared)
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    instance = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    logger.info(instance)
    # the research runner fetched recbole.utils.get_trainer here, which did not return GraftTrainer
    trainer_cls = GraftTrainer if str(config["model"]).upper() == "GRAFT" else get_trainer(
        config["MODEL_TYPE"], config["model"])
    trainer = trainer_cls(config, instance)
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config["show_progress"]
    )
    logger.info("best valid : %s", best_valid_result)
    logger.info("validation-only complete; test result intentionally omitted")
    return best_valid_score, best_valid_result


def main():
    parser = argparse.ArgumentParser(description="GRAFT / RecBole runner")
    parser.add_argument("--model", default="GRAFT")
    parser.add_argument("--dataset", default=None, help="defaults to the 'dataset' key of the configs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--data_path", default=os.path.join(HERE, "dataset"),
                        help="directory holding one sub-directory per dataset")
    parser.add_argument("--config_files", default="configs/beauty.yaml",
                        help="comma- or space-separated yaml files (later files override earlier ones)")
    args, _extra = parser.parse_known_args()   # --key=value pairs are read by RecBole itself

    register(args.model)

    import torch
    from recbole.quick_start import run_recbole

    files = [c for c in args.config_files.replace(",", " ").split() if c]
    config_file_list = expand_config_files(files)
    config_dict = {"data_path": os.path.abspath(args.data_path)}
    if args.seed is not None:
        config_dict["seed"] = args.seed
    if not torch.cuda.is_available():
        # RecBole 1.2.0 re-derives device='cuda' from a non-empty default gpu_id; force the CPU
        config_dict.update({"use_gpu": False, "device": "cpu", "gpu_id": ""})

    if args.skip_test:
        run_validation_only(args.model, args.dataset, config_file_list, config_dict)
    else:
        run_recbole(model=args.model, dataset=args.dataset, config_file_list=config_file_list,
                    config_dict=config_dict)


if __name__ == "__main__":
    main()
