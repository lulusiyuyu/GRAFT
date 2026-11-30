"""MCD4SR (Emy-cv/MCD4SR @28b380e7) model wrapper used for the paper.

The locally adapted source is loaded from baselines/upstream/MCD4SR; the
two changes below are applied from outside:

1. Attention mask. The released MultiHeadAttention builds an additive -inf mask and then
   passes it to scaled_dot_product_attention as a boolean mask, where -inf becomes True
   ("attend") and the intended padding/causal mask is lost. We pass a real boolean mask
   (valid query x valid key, AND lower-triangular when causal). Everything else in the
   attention computation is the upstream one.
2. Evaluation scores. The upstream evaluation takes top-k over all columns including the
   padding column (index num_items); we set that column to -inf. Optionally the user's
   history items are also set to -inf (`mask_history=True`). This history mask is NOT
   part of upstream MCD4SR and NOT part of our protocol (RecBole/GRAFT and every other
   baseline rank the full catalogue); the paper's MCD4SR numbers are unmasked. See
   README.md for how the masked validation was used for checkpoint selection.

The training loss is the official one (ICLA + SIMW + BALW + MOCT).
"""
import sys
from types import SimpleNamespace

import torch

from baselines.adapters.common import upstream_dir

_UP = upstream_dir("MCD4SR")
for _p in (str(_UP / "evaluate"), str(_UP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modules.model_denoiser_main import EncoderDecoderRetrievalModel  # noqa: E402


def boolean_attention_mask(query_valid, key_valid, is_causal):
    """(B, 1, Lq, Lk) boolean mask, True = may attend."""
    mask = query_valid[:, None, :, None] & key_valid[:, None, None, :]
    if is_causal:
        lq, lk = query_valid.shape[1], key_valid.shape[1]
        causal = torch.ones((lq, lk), dtype=torch.bool, device=query_valid.device).tril()
        mask = mask & causal[None, None, :, :]
    return mask


def mask_eval_scores(scores, num_items, history=None, valid=None):
    """Padding column (index num_items) -> -inf; optionally the valid history items too."""
    scores = scores.clone()
    scores[:, num_items] = -torch.inf
    if history is not None:
        scores.scatter_(1, history.masked_fill(~valid, num_items), -torch.inf)
    return scores


class MCD4SRModel(EncoderDecoderRetrievalModel):
    """Upstream EncoderDecoderRetrievalModel + the attention-mask fix + eval-score masking."""

    def __init__(self, *args, mask_history=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_history = bool(mask_history)

    def forward(self, batch, device=None, args=None, epoch=None):
        output = super().forward(batch, device=device, args=args, epoch=epoch)
        if self.training:
            return output
        if self.mask_history:
            scores = mask_eval_scores(output[0][3], self.num_items, batch.hist.to(output[0][3].device),
                                      batch.seq_mask.to(output[0][3].device))
        else:
            scores = mask_eval_scores(output[0][3], self.num_items)
        output[1] = torch.topk(scores, k=self.top_k, dim=-1).indices
        return output


def model_config(text_feat_path, image_feat_path, num_items, hidden_size=64):
    """Hyperparameters of the paper's runs (upstream defaults, width 64, 256-d features)."""
    return SimpleNamespace(
        text_feat_path=str(text_feat_path), image_feat_path=str(image_feat_path),
        text_dim=256, visual_dim=256, attn_embed_dim=hidden_size, hidden_size=hidden_size,
        num_items=num_items, temperature=0.2, max_seq_len=50, dropout=0.1, attn_heads=8,
        attn_layers=4, top_k=50, emb_dropout=0.3, mu=2.0, moct_t=5.0, w_icla=0.4, w_simw=1.0,
        w_balw=0.1, w_moct=0.1, weight_decay=0.01)


def build_model(config, mask_history=False):
    return MCD4SRModel(text_dim=config.text_dim, visual_dim=config.visual_dim, attn_dim=config.attn_embed_dim,
                       dropout=config.dropout, attn_heads=config.attn_heads, encoder_layers=config.attn_layers,
                       max_pos=config.max_seq_len, top_k=config.top_k, args=config, mask_history=mask_history)
