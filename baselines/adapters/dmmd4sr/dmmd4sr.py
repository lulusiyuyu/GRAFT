"""RecBole adapter for the official DMMD4SR network (ACM MM'25, luweihai/DMMD4SR @f5e00a3a).

`src/models.py` (with its `modules` and `diffusion` imports) is loaded from
baselines/upstream/DMMD4SR (see baselines/fetch.sh) without modification. The RecBole
wrapper supplies the benchmark split, the full-catalog CE loss over the real items and the
full-rank evaluator; the text/image tables are the shared frozen 256-d channels exported by
baselines/adapters/dmmd4sr/prepare_features.py. When a batch has fewer rows than clusters
the intent clustering falls back to a Gumbel assignment (the upstream k-means needs at
least n_clusters rows); this only affects the last, short batch of an epoch.
"""

from pathlib import Path
import importlib.util
from types import SimpleNamespace
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.utils import InputType


from baselines.adapters.common import resolve, upstream_dir

UPSTREAM = upstream_dir("DMMD4SR") / "src"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load DMMD4SR source {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_official_model():
    # models.py uses bare `modules` and `diffusion` imports. Provide those names
    # only while loading, then restore the process namespace.
    previous = {name: sys.modules.get(name) for name in ("modules", "diffusion")}
    try:
        sys.modules["modules"] = _load_module(
            "dmmd4sr_official_modules", UPSTREAM / "modules.py"
        )
        sys.modules["diffusion"] = _load_module(
            "dmmd4sr_official_diffusion", UPSTREAM / "diffusion.py"
        )
        models = _load_module("dmmd4sr_official_models", UPSTREAM / "models.py")
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return models.SASRecModel


OfficialDMMD4SR = _load_official_model()


def _patch_small_batch_clustering(model):
    official = model.intent_cluster

    def compatible(input_tensor, n_clusters):
        if input_tensor.size(0) >= n_clusters:
            return official(input_tensor, n_clusters)
        flattened = input_tensor.reshape(input_tensor.size(0), -1)
        centers = flattened[
            torch.randint(0, flattened.size(0), (n_clusters,), device=input_tensor.device)
        ].clone()
        labels = F.gumbel_softmax(model.mlp(flattened), tau=0.1, hard=True)
        for idx in range(n_clusters):
            members = labels[:, idx].bool()
            if bool(members.any()):
                centers[idx] = flattened[members].mean(dim=0)
        return centers.view(n_clusters, input_tensor.size(1), input_tensor.size(2)), labels.argmax(1)

    model.intent_cluster = compatible


class DMMD4SR(SequentialRecommender):
    """Use the authors' network with the project's split and full-rank evaluator."""

    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        feature_root = resolve(config["dmmd_feature_dir"])
        dataset_name = str(config["dataset"])
        text_path = feature_root / f"{dataset_name}_text.pt"
        image_path = feature_root / f"{dataset_name}_image.pt"
        if not text_path.exists() or not image_path.exists():
            raise FileNotFoundError(
                f"Prepared DMMD4SR features missing: {text_path}, {image_path}"
            )

        sequence_width = int(dataset.field2seqlen[self.ITEM_SEQ])
        args = SimpleNamespace(
            item_size=self.n_items + 1,  # authors reserve one extra mask item
            hidden_size=int(config["hidden_size"]),
            max_seq_length=sequence_width,
            num_hidden_layers=int(config["n_layers"]),
            num_attention_heads=int(config["n_heads"]),
            hidden_act=config["hidden_act"],
            attention_probs_dropout_prob=float(config["attn_dropout_prob"]),
            hidden_dropout_prob=float(config["hidden_dropout_prob"]),
            initializer_range=float(config["initializer_range"]),
            n_clusters=int(config["dmmd_n_clusters"]),
            lambda_history=float(config["dmmd_lambda_history"]),
            lambda_intent=float(config["dmmd_lambda_intent"]),
            is_use_mm=True,
            is_use_text=True,
            is_use_image=True,
            is_use_cross=True,
            pretrain_emb_dim=int(config["dmmd_feature_dim"]),
            text_embedding_path=str(text_path),
            image_embedding_path=str(image_path),
            cuda_condition=config["device"].type == "cuda",
        )
        self.backbone = OfficialDMMD4SR(args)
        self.backbone.denoise_weight = float(config["dmmd_denoise_weight"])
        _patch_small_batch_clustering(self.backbone)
        self.rec_weight = float(config["dmmd_rec_weight"])
        self.modal_loss_weight = float(config["dmmd_modal_loss_weight"])
        self.diff_loss_weight = float(config["dmmd_diff_loss_weight"])
        self.loss_fct = nn.CrossEntropyLoss()
        self.hidden_size = args.hidden_size
        self.sequence_width = sequence_width

    def _encode(self, item_seq, item_seq_len, training):
        encoded, text_loss, image_loss, diffusion_loss = self.backbone(
            item_seq, is_train=training
        )
        output = self.gather_indexes(encoded, item_seq_len - 1)
        return output, text_loss, image_loss, diffusion_loss

    def calculate_loss(self, interaction):
        output, text_loss, image_loss, diffusion_loss = self._encode(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], True
        )
        logits = output @ self.backbone.item_embeddings.weight[: self.n_items].t()
        rec_loss = self.loss_fct(logits, interaction[self.POS_ITEM_ID])
        return (
            self.rec_weight * rec_loss
            + self.modal_loss_weight * (text_loss + image_loss)
            + self.diff_loss_weight * diffusion_loss
        )

    def predict(self, interaction):
        output, _, _, _ = self._encode(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], False
        )
        item_embedding = self.backbone.item_embeddings(interaction[self.ITEM_ID])
        return (output * item_embedding).sum(-1)

    def full_sort_predict(self, interaction):
        output, _, _, _ = self._encode(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN], False
        )
        return output @ self.backbone.item_embeddings.weight[: self.n_items].t()
