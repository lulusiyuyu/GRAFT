"""RecBole adapter for the official SGP4SR model (AAAI'26, changhongli1/SGP4SR @62e894af).

The upstream `sgp.py` is loaded from baselines/upstream/SGP4SR (see baselines/fetch.sh) and
subclassed; nothing in the upstream checkout is modified. Adaptations at the boundary:
  1. features: the shared frozen 256-d text (channel 0) and image (channel 1) tables from
     dataset/<ds>/vlm_emb_recbole.npy, already in RecBole internal-id order;
  2. the co-occurrence graph is built from each user's longest training row of the
     pre-split benchmark train file (the released code expects one final training history
     per user from an unreleased loader);
  3. `sgp.py` imports AttackRTransformerEncoder from an unreleased RecBole fork without
     using it; a placeholder is injected while the module loads;
  4. the methods below re-state upstream methods; the differences are listed so that a
     reader can judge them:
       extract_common_and_complement  device-agnostic (upstream calls .cuda()); same output;
       get_knn_adj_mat                excludes the PAD column (item 0) from both the content
                                      and the co-occurrence neighbour lists;
       get_center                     MiniBatchKMeans(random_state=100, as upstream, n_init=3)
                                      and a vectorised one-hot cluster-membership matrix;
       compute_max_similarity_index   Gumbel-softmax in training as upstream, a plain softmax
                                      at evaluation (upstream also samples Gumbel noise at
                                      evaluation, which makes test scores random);
       predict                        added for RecBole's sampled path (unused: full ranking).
"""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans


from baselines.adapters.common import upstream_dir

UPSTREAM = upstream_dir("SGP4SR")


def _load_official_model():
    import recbole.model.layers as layers

    # The released model imports this unused class from an unreleased RecBole fork.
    sentinel = object()
    old = getattr(layers, "AttackRTransformerEncoder", sentinel)
    layers.AttackRTransformerEncoder = object
    sys.path.insert(0, str(UPSTREAM))
    try:
        spec = importlib.util.spec_from_file_location("sgp4sr_official", UPSTREAM / "sgp.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load SGP4SR source: {UPSTREAM / 'sgp.py'}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(UPSTREAM))
        if old is sentinel:
            delattr(layers, "AttackRTransformerEncoder")
        else:
            layers.AttackRTransformerEncoder = old
    return module.SGP


OfficialSGP4SR = _load_official_model()


class SGP4SR(OfficialSGP4SR):
    """Use the released model with aligned features and benchmark sequences."""

    def __init__(self, config, dataset):
        # RecBole resolves data_path to <data root>/<dataset>
        bank_path = Path(config["data_path"]) / "vlm_emb_recbole.npy"
        bank = np.load(bank_path)
        if bank.ndim != 3 or bank.shape[0] != dataset.item_num or bank.shape[1] < 2:
            raise ValueError(
                f"Unexpected SGP4SR feature bank {bank_path}: {bank.shape}, "
                f"items={dataset.item_num}"
            )
        text = torch.from_numpy(bank[:, 0, :].copy()).float()
        image = torch.from_numpy(bank[:, 1, :].copy()).float()
        dataset.text_embedding = nn.Embedding.from_pretrained(
            text, freeze=True, padding_idx=0
        )
        dataset.image_embedding = nn.Embedding.from_pretrained(
            image, freeze=True, padding_idx=0
        )

        # The unreleased data loader supplied one final training history per user.
        # Reconstruct that boundary from the shared benchmark train dataset.
        sequence_field = config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]
        length_field = config["ITEM_LIST_LENGTH_FIELD"]
        users = dataset.inter_feat[config["USER_ID_FIELD"]]
        lengths = dataset.inter_feat[length_field]
        _, counts = torch.unique_consecutive(users, return_counts=True)
        selected = []
        offset = 0
        for count in counts.tolist():
            local = int(lengths[offset : offset + count].argmax())
            selected.append(offset + local)
            offset += count
        selected = torch.tensor(selected, dtype=torch.long)
        co_data = dataset.inter_feat[sequence_field][selected]
        co_lens = lengths[selected]
        super().__init__(config, dataset, co_data, co_lens)
        # The official global initializer also visits frozen modality embeddings.
        # Restore the aligned banks so checkpoints retain auditable features.
        self.image_embedding.weight.data.copy_(image.to(self.device))
        self.text_embedding.weight.data.copy_(text.to(self.device))

    def extract_common_and_complement(self, a, b, n):
        rows = []
        for row_a, row_b in zip(a.cpu().tolist(), b.cpu().tolist()):
            common = list(set(row_a) & set(row_b))
            remaining = [value for value in row_a if value not in common]
            values = (common + remaining)[:n]
            values.extend([-1] * (n - len(values)))
            rows.append(values)
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def get_knn_adj_mat(self, mm_embeddings):
        context_norm = F.normalize(mm_embeddings, p=2, dim=-1, eps=1.0e-12)
        similarity = context_norm @ context_norm.t()
        similarity[:, 0] = -torch.inf
        _, modality_neighbors = torch.topk(
            similarity, int(self.knn_k * self.miu_m), dim=-1
        )
        co_scores = self.co_seq.clone()
        co_scores[:, 0] = -torch.inf
        _, co_neighbors = torch.topk(co_scores, int(self.knn_k * self.miu_c), dim=-1)
        neighbors = self.extract_common_and_complement(
            modality_neighbors, co_neighbors, self.knn_k
        )
        size = similarity.size()
        del similarity, co_scores
        rows = torch.arange(neighbors.size(0), device=self.device).unsqueeze(1)
        rows = rows.expand(-1, self.knn_k)
        indices = torch.stack((rows.flatten(), neighbors.flatten()), dim=0)
        return indices, self.compute_normalized_laplacian(indices, size)

    def get_center(self, embeddings):
        values = embeddings.detach().cpu().numpy()
        kmeans = MiniBatchKMeans(
            n_clusters=self.means_k,
            init_size=1024,
            batch_size=1024,
            random_state=100,
            n_init=3,
        )
        labels = torch.from_numpy(kmeans.fit_predict(values)).long().to(self.device)
        sense = F.one_hot(labels, num_classes=self.means_k).t().float()
        sense = sense / sense.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return sense, labels.cpu()

    def compute_max_similarity_index(self, sequence, centers):
        similarity = sequence @ centers.transpose(1, 2)
        reshaped = similarity.reshape(-1, self.means_k)
        if self.training:
            weights = F.gumbel_softmax(reshaped, tau=1.0, hard=False)
        else:
            weights = torch.softmax(reshaped, dim=-1)
        return weights.view(sequence.size(0), sequence.size(1), self.means_k)

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        sequence, visual, textual = self.forward(item_seq, item_seq_len)
        item, visual_items, textual_items = self.mod()
        score = (sequence * item[test_item]).sum(dim=-1)
        score += self.mb * (visual * visual_items[test_item]).sum(dim=-1)
        score += (1.0 - self.mb) * (textual * textual_items[test_item]).sum(dim=-1)
        return score
