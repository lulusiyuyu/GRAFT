# -*- coding: utf-8 -*-
"""MQSA-TED -- a RecBole 1.2.0 re-implementation of the WSDM'24 baseline (arXiv:2311.01056).

This module reimplements the baseline from the paper:
a Multi-Query Self-Attention (MQSA) sequential encoder plus Transition-aware Embedding
Distillation (TED), which distills item-to-item transition statistics into the item
embedding table:

    e_last  = E_id[last]                                   # (B,d) embedding of the last item
    e_logp  = log_softmax((e_last @ E_id^T) / ted_tau)     # (B,N) embedding-bypass log-probs
    teacher = counts(last -> .) / sum(counts)              # transition row P(j | last)
    L_ted   = - sum_j teacher_j * e_logp[nbr_j]
    L       = CE(next item | h_last @ E_id^T) + ted_weight * L_ted

The teacher is the same successor graph GRAFT's successor distillation reads
(<feature_dir>/trans_nbr_recbole.npy and trans_cnt_recbole.npy, RecBole internal-id order,
row 0 = PAD, built from the training histories only). The difference is where the
distillation lands: TED shapes the context-free item embeddings (e_last @ E_id^T), whereas
successor distillation shapes the encoder's context-conditioned next-item distribution.

MQSA: one query projection per head and a single key head and single value head shared
by all query heads; causal attention, learned positions, pre-LN blocks, GELU FFN.
With ted_weight = 0 the model is plain MQSA trained with next-item CE.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


# ===================================================================================
#  MQSA — Multi-Query Self-Attention block
# ===================================================================================
class _MultiQueryAttention(nn.Module):
    r"""Multi-Query Attention (Shazeer 2019), the MQSA efficiency variant.

    SEPARATE Query per head (n_heads * d_head), SHARED single Key and single Value head
    (d_head each) broadcast across all query heads.  Causal-masked.

        Q : (B,T,n_heads,d_head)        (per-head query)
        K : (B,T,d_head)                (one shared key head)
        V : (B,T,d_head)                (one shared value head)
        attn_h = softmax( Q_h K^T / sqrt(d_head) + causal_mask ) V        (per head h)
        out    = concat_h(attn_h) W_o

    vs standard MHA (separate K,V per head) this uses 1/n_heads of the K/V projection
    size — the MQSA cost reduction the paper highlights.
    """

    def __init__(self, d, n_heads, dropout=0.2):
        super().__init__()
        assert d % n_heads == 0, f"d={d} must be divisible by n_heads={n_heads}"
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        # separate query per head (full d), single shared key + single shared value head (d_head).
        self.q_proj = nn.Linear(d, d)                 # -> (B,T, n_heads*d_head)
        self.k_proj = nn.Linear(d, self.d_head)       # -> (B,T, d_head)  [ONE shared key head]
        self.v_proj = nn.Linear(d, self.d_head)       # -> (B,T, d_head)  [ONE shared value head]
        self.o_proj = nn.Linear(d, d)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_head)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,T,dh)
        k = self.k_proj(x)                                                        # (B,T,dh)  shared
        v = self.v_proj(x)                                                        # (B,T,dh)  shared
        # broadcast the single K/V head across all query heads:
        k = k.unsqueeze(1)                                                        # (B,1,T,dh)
        v = v.unsqueeze(1)                                                        # (B,1,T,dh)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale               # (B,H,T,T)
        causal = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal.view(1, 1, T, T), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)                                              # (B,H,T,dh)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d)                # (B,T,d)
        return self.resid_dropout(self.o_proj(out))


class _MQSABlock(nn.Module):
    """Pre-LN causal MQSA block: x + MQA(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d, n_heads, ff_mult=4, dropout=0.2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = _MultiQueryAttention(d, n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d * ff_mult, d), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class _MQSAEncoder(nn.Module):
    """Stacked causal MQSA blocks; returns the full sequence of hidden states."""

    def __init__(self, d=64, n_layers=2, n_heads=2, ff_mult=4, dropout=0.2):
        super().__init__()
        self.blocks = nn.ModuleList([
            _MQSABlock(d, n_heads, ff_mult=ff_mult, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)        # (B,T,d)


# ===================================================================================
#  MQSA-TED model
# ===================================================================================
class MQSA_TED(SequentialRecommender):
    r"""MQSA-TED (WSDM'24) — MQSA sequential encoder + Transition-aware Embedding Distillation.

    loss = CE(next-item | h_last·E_id^T)  +  ted_weight * TED(e_last·E_id^T/τ || transition row)

    M0 (ted_weight=0): plain MQSA + next-item CE (the TED term is not added).
    """

    def __init__(self, config, dataset):
        super(MQSA_TED, self).__init__(config, dataset)

        # ----- backbone hyperparameters (d=64 to match the unified protocol) -----
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]            # == d
        self.inner_size = config["inner_size"]              # == d * ff_mult
        self.ff_mult = max(1, int(round(self.inner_size / max(self.hidden_size, 1))))
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]
        self.loss_type = config["loss_type"]

        # ----- TED (Transition-aware Embedding Distillation) hyperparameters -----
        # M0: ted_weight=0 ⇒ TED term not added ⇒ plain MQSA + CE.
        def _f(key, default):
            v = config[key]
            return float(v) if v is not None else float(default)

        def _i(key, default):
            v = config[key]
            return int(v) if v is not None else int(default)

        self.ted_weight = _f("ted_weight", 0.0)             # KD weight; 0 => no-op
        self.ted_tau = _f("ted_tau", 0.1)                   # embedding-bypass softmax temperature (<1 sharpens)
        self.ted_k = _i("ted_k", 10)                        # # of top successors used as the teacher support

        # ----- core embeddings -----
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.emb_LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        self.mqsa_encoder = _MQSAEncoder(
            d=self.hidden_size, n_layers=self.n_layers, n_heads=self.n_heads,
            ff_mult=self.ff_mult, dropout=self.hidden_dropout_prob,
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()           # pad row stays 0

        # ----- transition teacher graph (TED source; same graph as successor distillation) -----
        # trans_nbr_recbole.npy / trans_cnt_recbole.npy: (N,20) top-k directional successors +
        # raw transition counts, already in RecBole internal-id order, row 0 = PAD (all zero).
        self._load_transition_graph(config)

        n_params = sum(p.numel() for p in self.parameters())
        self.logger.info(
            f"[MQSA-TED] trainable params = {n_params:,} (d={self.hidden_size}, "
            f"L={self.n_layers}, MQA-heads={self.n_heads}, ff={self.inner_size}); "
            f"TED: ted_weight={self.ted_weight} ted_tau={self.ted_tau} ted_k={self.ted_k} "
            f"(embedding-bypass distillation)"
        )

    # ------------------------------------------------------------------ #
    #  init                                                              #
    # ------------------------------------------------------------------ #
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    # ------------------------------------------------------------------ #
    #  transition graph (TED teacher) loading                            #
    # ------------------------------------------------------------------ #
    def _feature_dir(self, config):
        fd = config["feature_dir"]
        if fd:
            return fd
        dp = config["data_path"]
        ds = config["dataset"]
        if dp and ds and os.path.isdir(os.path.join(dp, ds)):
            return os.path.join(dp, ds)
        if dp and os.path.isdir(dp):
            return dp
        return os.path.join(dp or ".", ds or "")

    def _load_transition_graph(self, config):
        fdir = self._feature_dir(config)
        N = self.n_items

        def _opt_load(name):
            p = os.path.join(fdir, name)
            return np.load(p) if os.path.exists(p) else None

        tnbr = _opt_load("trans_nbr_recbole.npy")
        tcnt = _opt_load("trans_cnt_recbole.npy")
        if tnbr is not None and tcnt is not None:
            self.register_buffer("trans_nbr", torch.from_numpy(tnbr.astype(np.int64)))
            self.register_buffer("trans_cnt", torch.from_numpy(tcnt.astype(np.float32)))
            self.logger.info(
                f"[MQSA-TED] loaded transition teacher graph from {fdir} "
                f"(trans_nbr {tuple(tnbr.shape)}, trans_cnt {tuple(tcnt.shape)})"
            )
        elif self.ted_weight > 0:
            raise FileNotFoundError(
                f"[MQSA-TED] ted_weight>0 but trans_nbr_recbole.npy / trans_cnt_recbole.npy "
                f"are missing in {fdir} (build them with data_prep)"
            )
        else:
            # ted_weight = 0: plain MQSA; the buffers are never read.
            self.register_buffer("trans_nbr", torch.zeros(N, 20, dtype=torch.long))
            self.register_buffer("trans_cnt", torch.zeros(N, 20))

    # ------------------------------------------------------------------ #
    #  encoder forward → h_last (B,d)                                     #
    # ------------------------------------------------------------------ #
    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        ).unsqueeze(0).expand_as(item_seq)
        x = self.item_embedding(item_seq) + self.position_embedding(position_ids)
        x = self.emb_LayerNorm(x)
        x = self.dropout(x)
        h = self.mqsa_encoder(x)                              # (B,T,d)
        # RecBole right-pads sequences; gather the true last real item (at len-1).
        return self.gather_indexes(h, item_seq_len - 1)      # (B,d)

    # ------------------------------------------------------------------ #
    #  TED — Transition-aware Embedding Distillation                     #
    #  (embedding-bypass)
    # ------------------------------------------------------------------ #
    def _ted_loss(self, item_seq, item_seq_len):
        """Distill the (last item's) transition distribution into the EMBEDDING-BYPASS
        scores e_last·E_id^T / τ (not the encoder output head)."""
        last = item_seq.gather(1, (item_seq_len - 1).view(-1, 1)).squeeze(1).clamp_min(0)  # (B,) most-recent item
        Ew = self.item_embedding.weight                       # (N,d) tied item embeddings
        e_last = Ew[last]                                      # (B,d)
        e_logp = F.log_softmax((e_last @ Ew.t()) / self.ted_tau, dim=-1)  # (B,N) emb-bypass log-probs (τ-sharpened)
        nbr = self.trans_nbr[last, :self.ted_k]               # (B,k) top-k successors of the last item
        cnt = self.trans_cnt[last, :self.ted_k].clamp_min(0).to(e_logp.dtype)
        teacher = cnt / cnt.sum(1, keepdim=True).clamp_min(1e-8)          # P(j|last)
        valid = ((nbr > 0).any(1) & (last > 0)).to(e_logp.dtype)
        l_ted = -(teacher * e_logp.gather(1, nbr)).sum(1)     # KD( teacher || emb-bypass )
        return (l_ted * valid).sum() / valid.sum().clamp_min(1.0)

    # ------------------------------------------------------------------ #
    #  loss                                                              #
    #  M0: ted_weight=0 => plain MQSA + next-item CE (TED not added).     #
    # ------------------------------------------------------------------ #
    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            loss = self.loss_fct(pos_score, neg_score)
        else:  # CE
            logits = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
            loss = self.loss_fct(logits, pos_items)

        # TED auxiliary (embedding-bypass distillation). M0: ted_weight=0 ⇒ not added.
        if self.ted_weight > 0:
            loss = loss + self.ted_weight * self._ted_loss(item_seq, item_seq_len)
        return loss

    # ------------------------------------------------------------------ #
    #  inference: standard h_last·E_id^T (TED only shapes E_id at train)  #
    # ------------------------------------------------------------------ #
    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        return torch.mul(seq_output, test_item_emb).sum(dim=1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        return torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
