# -*- coding: utf-8 -*-
"""RecBole 1.2.0 compatibility: numpy >= 2 aliases, optional-dependency stubs, model registration,
and loading of research checkpoints."""

import contextlib
import importlib.machinery
import pickle
import sys
import types
import warnings

__all__ = ["apply_recbole_compat", "register_model", "register_graft", "load_checkpoint"]


def apply_recbole_compat():
    """Make RecBole 1.2.0 run under numpy >= 2 and without lightgbm / xgboost installed.

    RecBole uses numpy aliases removed in numpy 2 (``np.float_``, ``np.bool8`` ...), and its model
    discovery imports ``recbole.model.exlib_recommender``, which references ``lightgbm.Booster`` and
    ``xgboost.Booster`` at import time. Idempotent.
    """
    import numpy as _np

    for name, val in [
        ("float_", _np.float64), ("float", _np.float64),
        ("int_", _np.int64), ("int", int),
        ("bool", bool), ("bool_", _np.bool_),
        ("object", object), ("object_", _np.object_),
        ("complex_", _np.complex128),
        ("unicode_", _np.str_), ("unicode", str),
        ("str_", _np.str_), ("string_", _np.bytes_),
        ("long", int),
        ("bool8", _np.bool_), ("int0", _np.intp), ("uint0", _np.uintp),
        ("float96", _np.longdouble), ("float128", _np.longdouble),
        ("typeDict", _np.sctypeDict if hasattr(_np, "sctypeDict") else {}),
        ("sctypeNA", {}), ("typeNA", {}),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)   # numpy 2 warns on hasattr(np, "object")
            missing = not hasattr(_np, name)
        if missing:
            setattr(_np, name, val)
    for mod in ("lightgbm", "xgboost"):
        if mod not in sys.modules:
            stub = types.ModuleType(mod)
            stub.Booster = object
            stub.DMatrix = object
            stub.Dataset = object
            sys.modules[mod] = stub


def register_model(model_name, model_cls, dataset_cls=None, source_file=None):
    """Make ``model_cls`` discoverable by RecBole's ``get_model`` (and ``create_dataset``).

    ``get_model`` imports ``recbole.model.sequential_recommender.<name_lower>`` and reads the class
    of the same name from it, so a synthetic submodule with a real ``__spec__`` is injected.
    ``create_dataset`` looks up ``recbole.data.dataset.<ModelName>Dataset``.
    """
    import recbole.model.sequential_recommender as seqmod

    name_lower = model_name.lower()
    mod_path = f"recbole.model.sequential_recommender.{name_lower}"
    shim = types.ModuleType(mod_path)
    setattr(shim, model_name, model_cls)
    shim.__spec__ = importlib.machinery.ModuleSpec(mod_path, loader=None)
    if source_file:
        shim.__file__ = source_file
    sys.modules[mod_path] = shim
    setattr(seqmod, name_lower, shim)
    setattr(seqmod, model_name, model_cls)
    if dataset_cls is not None:
        import recbole.data.dataset as dsmod

        setattr(dsmod, f"{model_name}Dataset", dataset_cls)
    return model_cls


def register_graft():
    from graft import model as graft_model

    return register_model("GRAFT", graft_model.GRAFT, source_file=graft_model.__file__)


# research checkpoints pickle their config with model_class = model.graft.GRAFT
_CLASS_ALIASES = {("model.graft", "GRAFT"): ("graft.model", "GRAFT")}


class _AliasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module, name = _CLASS_ALIASES.get((module, name), (module, name))
        return super().find_class(module, name)


_alias_pickle = types.SimpleNamespace(
    Unpickler=_AliasUnpickler, load=pickle.load, loads=pickle.loads, dump=pickle.dump,
    dumps=pickle.dumps, Pickler=pickle.Pickler, __name__="pickle",
)


def load_checkpoint(path, map_location="cpu"):
    """``torch.load`` a RecBole checkpoint, resolving the research class path ``model.graft.GRAFT``
    to :class:`graft.model.GRAFT`. Checkpoints are trusted pickles (``weights_only=False``)."""
    import torch

    apply_recbole_compat()
    return torch.load(path, map_location=map_location, weights_only=False, pickle_module=_alias_pickle)


@contextlib.contextmanager
def cpu_config(config):
    """Point a stored RecBole Config at the CPU (for evaluation on a machine without the GPU)."""
    import torch

    fcd = config.final_config_dict
    old = {k: fcd.get(k) for k in ("device", "gpu_id", "use_gpu")}
    fcd.update({"device": torch.device("cpu"), "gpu_id": "", "use_gpu": False})
    try:
        yield config
    finally:
        fcd.update(old)
