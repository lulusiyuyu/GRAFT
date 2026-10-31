# -*- coding: utf-8 -*-
"""GRAFT model for RecBole 1.2.0.

Equation numbers refer to Section 4 (Method) of the paper.

Backbone (Section 4.2)
    Eq. 2   phi(v) = P_t v_t + P_im v_im + P_mm v_mm            ``_vlm_item_matrix``, ``_stream_vlm``
    Eq. 3   x = LN(z + MLP(z)), z = e + o                       ``_proc_stream`` (+ input dropout)
    Eq. 4   pre-norm causal Transformer blocks, final LN        ``_CausalAttnBlock``, ``_TransformerBackbone``
    Eq. 5   time-gap buckets                                    built offline (``interval_list`` field)
    Eqs. 6-7 time-gated two-expert FFN                          ``_TimeGatedMoEFFN``
    Eq. 8   s = h_id . E_id + h_vlm . phi(v)                    ``_two_stream_scores``
    Eq. 9   focal cross-entropy on the ground-truth term        ``calculate_loss``
Coldness gate (Section 4.3)
    Eq. 10  centred log(1 + f), g = sigmoid(-c * pi)            ``_compute_item_logpop`` (+ gates in the losses)
Content graph (Section 4.4); the graph of Eq. 11 is built offline
    Eq. 12  anchor initialization                               ``_apply_anchor_init``
    Eqs. 13-14 coldness-gated label smoothing                   ``calculate_loss``
    Eq. 15  asymmetric contrastive attraction                   ``_attraction_loss``
Behavior graph (Section 4.5); the counts of Eq. 17 are built offline
    Eqs. 18-19 successor distillation                           ``calculate_loss``
Objective and inference (Section 4.6)
    Eq. 21  L = L_ce + lambda_succ L_succ + lambda_attr L_attr  ``calculate_loss``
    Alg. 1  export without graphs, Phi precomputed              ``serving_mode`` / ``serving_feature_mode``

Implementation details that the equations leave implicit (all kept bit-for-bit from the
research code that produced the paper's numbers):

* Attention dropout equals the hidden dropout (``hidden_dropout_prob``); there is no separate
  attention-dropout knob. The input layer applies dropout ``emb_dropout`` (default: the hidden
  dropout) after the LayerNorm of Eq. 3, and the FFN / every expert applies the hidden dropout
  after the GELU and after the output projection.
* Histories are left-padded so that the most recent item sits at the last position. Pad positions
  carry their position embedding and are not key-masked; the causal mask is the only mask. The pad
  item (id 0) is never ranked: RecBole's full-sort evaluator sets its score to -inf.
* Eq. 10: f counts how often an item is a *target* in the training file; "trained items" are all
  items except the pad and the optional held-out items (``heldout_mask_file``, below), including items that never
  appear as a target. The gate constant c of label smoothing and of attraction can be overridden
  separately (``label_smooth_gate_c``, ``attract_gate_c``) for the inverted-gate and -Gate rows.
* Eq. 12: without held-out items the pad row (all zeros) takes part in the mean, the SVD and the
  standard deviation of the content table (effect ~ 1/|I|); with a held-out mask only trained
  items are used. The pad row of E_id is reset to zero afterwards.
* Eq. 13: the share denominator is ``clamp_min(1e-8)``, so the shares become zero if it vanishes.
* Eq. 15: the gate-weighted mean divides by ``max(sum_i g_i, 1)``; with batches of 1024 prefixes
  the sum is far above 1 and the clamp never binds. The positive is the nearest content neighbour
  n(i) (first column of the content graph); negatives are drawn uniformly from items 1..|I|-1 (or
  from the trained items when a held-out mask is given) and are not filtered against i or n(i).
* Eq. 18: zero counts (empty support slots) get weight (1e-9)^(1/T), i.e. effectively zero.
* Eq. 19: the mean runs over prefixes whose last item has at least one recorded successor. An
  optional coldness gate sigma(-c pi_l) on the last item (``succ_gate_c`` != 0) weights the
  numerator only; every reported configuration keeps it off (0).
* The focal factor (1 - p)^gamma is not detached.

Optional switches that no reported configuration turns on (kept because they are small and covered
by the equivalence tests): ``heldout_mask_file`` (a boolean row mask of items removed from every
training distribution, for strict new-item experiments) and ``succ_gate_c``.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender

from graft.config_aliases import resolve_model_hparams

# feature files: (public name, research name); a pair is read from one naming scheme only
_CONTENT_EMB = ("content_emb.npy", "vlm_emb_recbole.npy")
_SUCC_GRAPH = (("succ_nbr.npy", "succ_cnt.npy"), ("trans_nbr_recbole.npy", "trans_cnt_recbole.npy"))
_CONTENT_GRAPH = (("content_nbr.npy", "content_cos.npy"), ("vlm_nbr_recbole.npy", "vlm_cos_recbole.npy"))
# buffers used only by the training losses; the serving export drops them (Alg. 1)
TRAINING_ONLY_BUFFERS = ("trans_nbr", "trans_cnt", "vlm_nbr", "vlm_cos", "item_logpop")


# ===================================================================================
#  Backbone
# ===================================================================================
class _TimeGatedMoEFFN(nn.Module):
    """Time-gated soft mixture of FFN experts (Eqs. 6-7).

    ``out = sum_e softmax(W_g e_time + c_g)_e * expert_e(x)``. The experts start from identical
    weights and the gate from zero, so at initialization the layer equals one FFN.
    """

    def __init__(self, d, ff_mult, dropout, n_experts, gate_dim):
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d * ff_mult, d), nn.Dropout(dropout),
            ) for _ in range(n_experts)
        ])
        sd0 = self.experts[0].state_dict()
        for e in self.experts[1:]:
            e.load_state_dict(sd0)
        self.gate = nn.Linear(gate_dim, n_experts)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, gate_feat):
        # x: (B, T, d); gate_feat: (B, T, gate_dim) or None (uniform mix)
        B, T = x.shape[0], x.shape[1]
        if gate_feat is None:
            logits = x.new_zeros(B, T, self.n_experts)
        else:
            logits = self.gate(gate_feat)
        g = F.softmax(logits, dim=-1)                                # Eq. 6
        outs = torch.stack([e(x) for e in self.experts], dim=-1)    # (B, T, d, N)
        return (outs * g.unsqueeze(-2)).sum(dim=-1)                  # Eq. 7


class _CausalAttnBlock(nn.Module):
    """Pre-norm causal Transformer block (Eq. 4); the FFN is plain or time-gated (Eqs. 6-7).

    ``nn.MultiheadAttention`` uses the hidden dropout as its attention dropout.
    """

    def __init__(self, d, n_heads=4, ff_mult=4, dropout=0.2, moe_experts=1, moe_gate_dim=0):
        super().__init__()
        assert d % n_heads == 0, f"d={d} must be divisible by n_heads={n_heads}"
        self.d = d
        self.n_heads = n_heads
        self.moe = moe_experts > 1
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        if self.moe:
            self.ff = _TimeGatedMoEFFN(d, ff_mult, dropout, n_experts=moe_experts, gate_dim=moe_gate_dim)
        else:
            self.ff = nn.Sequential(
                nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d * ff_mult, d), nn.Dropout(dropout),
            )

    def _ff(self, z, gate_feat):
        return self.ff(z, gate_feat) if self.moe else self.ff(z)

    def forward(self, x, gate_feat=None):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        h_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + h_out
        x = x + self._ff(self.ln2(x), gate_feat)
        return x


class _TransformerBackbone(nn.Module):
    """Stack of ``n_layers`` causal blocks and a final LayerNorm; returns the last position (Eq. 4)."""

    def __init__(self, d=64, n_layers=3, n_heads=4, ff_mult=4, dropout=0.25,
                 moe_experts=1, moe_gate_dim=0):
        super().__init__()
        self.blocks = nn.ModuleList([
            _CausalAttnBlock(d, n_heads=n_heads, ff_mult=ff_mult, dropout=dropout,
                             moe_experts=moe_experts, moe_gate_dim=moe_gate_dim)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d)

    def forward(self, x, gate_feat=None):
        for b in self.blocks:
            x = b(x, gate_feat)
        x = self.norm(x)
        return x[:, -1]


# ===================================================================================
#  GRAFT
# ===================================================================================
class GRAFT(SequentialRecommender):
    r"""GRAFT: two-stream causal Transformer trained with content- and behavior-graph supervision.

    All graph signals enter only the training loss; inference is one forward pass of the two
    streams (Eq. 8) with no graph look-up.
    """

    def __init__(self, config, dataset):
        super(GRAFT, self).__init__(config, dataset)
        hp = resolve_model_hparams(config)
        self.hparams = hp

        # ----- backbone -----
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]        # d
        self.inner_size = config["inner_size"]          # FFN width (4d)
        self.ff_mult = max(1, int(round(self.inner_size / max(self.hidden_size, 1))))
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        _ed = hp["emb_dropout"]
        self.emb_dropout_prob = float(_ed) if _ed is not None else float(self.hidden_dropout_prob)
        self.initializer_range = config["initializer_range"]
        self.d_vlm = int(hp["d_vlm"])

        self.two_stream = bool(hp["two_stream"])
        self.focal_gamma = float(hp["focal_gamma"])
        self.time_moe_experts = int(hp["time_moe_experts"])
        self.time_gate_dim = int(hp["time_gate_dim"])
        self.time_n_buckets = int(hp["time_n_buckets"])
        self.serving_mode = bool(hp["serving_mode"])
        self.serving_feature_mode = hp["serving_feature_mode"]
        if self.serving_feature_mode not in ("raw", "projected"):
            raise ValueError("serving_feature_mode must be 'raw' or 'projected'")

        # ----- graph supervision -----
        self.succ_weight = float(hp["succ_weight"])                 # lambda_succ (Eq. 21)
        self.succ_temp = float(hp["succ_temp"])                     # T (Eq. 18)
        self.succ_k = int(hp["succ_k"])                             # k (Eq. 18)
        self.succ_gate_c = float(hp["succ_gate_c"])                 # 0 = ungated (all reported runs)
        self.label_smooth_eps = float(hp["label_smooth_eps"])       # epsilon (Eq. 13)
        self.label_smooth_k = int(hp["label_smooth_k"])             # m (Eq. 13)
        self.label_smooth_gate_c = float(hp["label_smooth_gate_c"])  # c (Eq. 10)
        self.attract_weight = float(hp["attract_weight"])           # lambda_attr (Eq. 21)
        self.attract_temp = float(hp["attract_temp"])               # tau (Eq. 15)
        self.attract_gate_c = float(hp["attract_gate_c"])           # c (Eq. 10)
        self.attract_stop_grad = bool(hp["attract_stop_grad"])      # sg (Eq. 15)
        self.attract_gated = bool(hp["attract_gated"])
        self.attract_num_neg = int(hp["attract_num_neg"])           # R (Eq. 15)
        self.anchor_alpha = float(hp["anchor_alpha"])               # alpha (Eq. 12)
        self.anchor_channel = int(hp["anchor_channel"])
        self.placement_control_weight = float(hp["placement_control_weight"])
        self.heldout_mask_file = hp["heldout_mask_file"]

        # per-position time-gap bucket field (Eq. 5), written by the data preparation
        self.INTERVAL_SEQ = config["INTERVAL_SEQ_FIELD"] or "interval_list"

        # ----- parameters. The registration order below fixes the RNG stream of the
        #       initialization and must not change (checkpoints and seeds depend on it). -----
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)   # E_id
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)      # o
        self.dropout = nn.Dropout(self.emb_dropout_prob)
        hd = self.hidden_size
        self.dynamics_mlp = nn.Sequential(            # MLP of Eq. 3 (d -> d/2 -> d, GELU)
            nn.Linear(hd, hd // 2),
            nn.GELU(),
            nn.Linear(hd // 2, hd),
        )
        self.fuser_norm = nn.LayerNorm(hd)            # LN of Eq. 3

        # content projections P_t, P_im, P_mm of Eq. 2 (no bias)
        if self.two_stream and not (self.serving_mode and self.serving_feature_mode == "projected"):
            self.proj_text = nn.Linear(self.d_vlm, self.hidden_size, bias=False)
            self.proj_image = nn.Linear(self.d_vlm, self.hidden_size, bias=False)
            self.proj_mm = nn.Linear(self.d_vlm, self.hidden_size, bias=False)

        # time-bucket embedding e_time of Eq. 6
        moe_gate_dim = 0
        if self.time_moe_experts > 1:
            self.E_time_gate = nn.Embedding(self.time_n_buckets, self.time_gate_dim)
            moe_gate_dim = self.time_gate_dim

        self.trm_encoder = _TransformerBackbone(
            d=self.hidden_size, n_layers=self.n_layers, n_heads=self.n_heads,
            ff_mult=self.ff_mult, dropout=self.hidden_dropout_prob,
            moe_experts=self.time_moe_experts, moe_gate_dim=moe_gate_dim,
        )

        # initialization: RecBole-style normal(0, initializer_range) for Linear/Embedding, then
        # (a) restore the no-op MoE init, (b) PyTorch default init for the input MLP, (c) small
        # init for the content projections so the content stream starts below the ID stream.
        self.apply(self._init_weights)
        self._reenforce_moe_noop_init()
        for layer in self.dynamics_mlp:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        if self.two_stream and hasattr(self, "proj_text"):
            for layer in (self.proj_text, self.proj_image, self.proj_mm):
                nn.init.normal_(layer.weight, std=0.02 / (self.d_vlm ** 0.5))

        # frozen buffers (RecBole internal-id order, row 0 = pad)
        self._load_features(config, dataset)

        if not self.serving_mode and self.anchor_alpha > 0:
            self._apply_anchor_init(self.anchor_alpha, self.anchor_channel)

        n_params = sum(p.numel() for p in self.parameters())
        self.logger.info(
            f"[GRAFT] params={n_params:,} d={self.hidden_size} L={self.n_layers} H={self.n_heads} "
            f"ff={self.inner_size} two_stream={self.two_stream} time_moe_experts={self.time_moe_experts} "
            f"focal_gamma={self.focal_gamma} | succ_weight={self.succ_weight} succ_temp={self.succ_temp} "
            f"succ_k={self.succ_k} | label_smooth_eps={self.label_smooth_eps} anchor_alpha={self.anchor_alpha} "
            f"attract_weight={self.attract_weight} gate_c=({self.label_smooth_gate_c},{self.attract_gate_c})"
            + (f" placement_control_weight={self.placement_control_weight}" if self.placement_control_weight else "")
            + (f" serving_mode={self.serving_feature_mode}" if self.serving_mode else "")
        )

    # compatibility with analysis scripts written against the research attribute name
    @property
    def multi_tower(self):
        return self.two_stream

    # ------------------------------------------------------------------ #
    #  initialization                                                    #
    # ------------------------------------------------------------------ #
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _reenforce_moe_noop_init(self):
        """``apply(_init_weights)`` re-randomizes the experts and the gate; restore identical
        experts and a zero gate so the MoE FFN equals one FFN at step 0 (Section 4.2)."""
        for blk in self.trm_encoder.blocks:
            ff = getattr(blk, "ff", None)
            if isinstance(ff, _TimeGatedMoEFFN):
                nn.init.zeros_(ff.gate.weight)
                nn.init.zeros_(ff.gate.bias)
                sd0 = ff.experts[0].state_dict()
                for e in ff.experts[1:]:
                    e.load_state_dict(sd0)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    # ------------------------------------------------------------------ #
    #  frozen features and graphs                                         #
    # ------------------------------------------------------------------ #
    def _feature_dir(self, config, dataset):
        fd = config["feature_dir"]
        if fd:
            return fd
        dp = config["data_path"]          # RecBole has already joined data_path and dataset
        if dp and os.path.isdir(dp):
            return dp
        return os.path.join(config["data_path"] or ".", config["dataset"] or "")

    def _load_features(self, config, dataset):
        fdir = self._feature_dir(config, dataset)

        def _opt_load(name):
            p = os.path.join(fdir, name)
            return np.load(p) if os.path.exists(p) else None

        def _first(names):
            for name in names:
                arr = _opt_load(name)
                if arr is not None:
                    return arr
            return None

        def _pair(schemes):
            for a, b in schemes:
                x = _opt_load(a)
                if x is not None:
                    y = _opt_load(b)
                    if y is None:
                        raise FileNotFoundError(f"{os.path.join(fdir, a)} found but {b} is missing")
                    return x, y
            return None, None

        N = self.n_items  # includes the pad slot

        # optional held-out rows (strict new items): excluded from every training distribution
        heldout = _opt_load(self.heldout_mask_file) if self.heldout_mask_file else None
        if heldout is None:
            heldout = np.zeros(N, dtype=np.bool_)
        heldout = np.asarray(heldout, dtype=np.bool_).reshape(-1)
        if len(heldout) != N:
            raise ValueError(f"heldout mask has {len(heldout)} rows, expected {N}")
        heldout[0] = False
        self.register_buffer("heldout_mask", torch.from_numpy(heldout), persistent=False)

        # frozen content table v (N, 3, d_v); channels text / image / fused
        if self.serving_mode and self.serving_feature_mode == "projected":
            self.vlm_bank = None
            self.register_buffer("vlm_projected_bank", torch.empty(N, self.hidden_size))   # Phi
        elif self.serving_mode:
            self.register_buffer("vlm_bank", torch.empty(N, 3, self.d_vlm))
        else:
            vlm = _first(_CONTENT_EMB)
            if vlm is not None:
                self.register_buffer("vlm_bank", torch.from_numpy(vlm.astype(np.float32)))
            else:
                self.vlm_bank = None
                if self.two_stream:
                    self.logger.warning("[GRAFT] two_stream is on but the content table is missing "
                                        "-- the content score is 0.")

        if self.serving_mode:
            # the serving model never reads graphs or popularity (Alg. 1); keep empty placeholders
            for name, dtype in (("trans_nbr", torch.long), ("trans_cnt", None), ("vlm_nbr", torch.long),
                                ("vlm_cos", None), ("item_logpop", None)):
                self.register_buffer(name, torch.empty(0, dtype=dtype) if dtype else torch.empty(0),
                                     persistent=False)
            return

        # behavior graph G_s: top successors and their counts C[a, b] (Eq. 17)
        tnbr, tcnt = _pair(_SUCC_GRAPH)
        if tnbr is not None:
            self.register_buffer("trans_nbr", torch.from_numpy(tnbr.astype(np.int64)))
            self.register_buffer("trans_cnt", torch.from_numpy(tcnt.astype(np.float32)))
        else:
            self.register_buffer("trans_nbr", torch.zeros(N, 20, dtype=torch.long))
            self.register_buffer("trans_cnt", torch.zeros(N, 20))

        # content graph G_c: top neighbours of the fused channel and their cosines (Eq. 11)
        vnbr, vcos = _pair(_CONTENT_GRAPH)
        if vnbr is not None:
            self.register_buffer("vlm_nbr", torch.from_numpy(vnbr.astype(np.int64)))
            self.register_buffer("vlm_cos", torch.from_numpy(vcos.astype(np.float32)))
        else:
            self.register_buffer("vlm_nbr", torch.zeros(N, 20, dtype=torch.long))
            self.register_buffer("vlm_cos", torch.zeros(N, 20))

        # centred log popularity pi of Eq. 10
        self.register_buffer("item_logpop", self._compute_item_logpop(dataset, N))

    def _compute_item_logpop(self, dataset, N):
        """pi_i = log(1 + f_i) - mean over trained items (Eq. 10); f counts training targets."""
        cnt = np.ones(N, dtype=np.float64)
        iid = self.ITEM_ID
        try:
            inter = dataset.inter_feat
            col = inter[iid]
            targets = col.numpy() if hasattr(col, "numpy") else np.asarray(col)
            targets = targets.astype(np.int64)
            fsl = getattr(dataset, "file_size_list", None)
            if fsl is not None and len(fsl) >= 1 and int(sum(fsl)) == len(targets):
                targets = targets[:int(fsl[0])]   # train block only (order train, valid, test)
            targets = targets[(targets > 0) & (targets < N)]
            np.add.at(cnt, targets, 1.0)
        except Exception as e:  # pragma: no cover - defensive
            self.logger.warning(f"[GRAFT] item popularity fell back to uniform: {e}")
        logp = np.log(cnt)
        trained = np.ones(N, dtype=bool)
        trained[0] = False
        if hasattr(self, "heldout_mask"):
            trained &= ~self.heldout_mask.cpu().numpy()
        logp[trained] -= logp[trained].mean()
        logp[~trained] = 0.0
        logp[0] = 0.0
        return torch.from_numpy(logp.astype(np.float32))

    # ------------------------------------------------------------------ #
    #  anchor initialization (Eq. 12)                                     #
    # ------------------------------------------------------------------ #
    def _apply_anchor_init(self, alpha, channel=2):
        """E_id <- (1 - alpha) E_id0 + alpha * sigma(E_id0) / sigma(Z) * Z, Z = (V - mean) U_d."""
        if self.vlm_bank is None:
            self.logger.warning("[GRAFT] anchor_alpha > 0 but the content table is missing -- skipped")
            return
        with torch.no_grad():
            E = self.item_embedding.weight  # (N, d)
            d = E.shape[1]
            proto_all = self.vlm_bank[:, channel, :].float()
            if not self.heldout_mask.any():
                # all rows, including the zero pad row (see module docstring)
                proto = proto_all - proto_all.mean(0, keepdim=True)
                Vh = torch.linalg.svd(proto, full_matrices=False).Vh
                comp = proto @ Vh[:d].T
                comp = comp / (comp.std() + 1e-8) * E.std()
                En = (1.0 - alpha) * E + alpha * comp.to(E.dtype)
                En[0].zero_()
                E.copy_(En)
            else:
                trained = ~self.heldout_mask
                trained[0] = False
                proto = proto_all[trained]
                mean = proto.mean(0, keepdim=True)
                centered = proto - mean
                Vh = torch.linalg.svd(centered, full_matrices=False).Vh
                comp = centered @ Vh[:d].T
                comp = comp / (comp.std() + 1e-8) * E[trained].std()
                En = E.clone()
                En[trained] = (1.0 - alpha) * E[trained] + alpha * comp.to(E.dtype)
                En[0].zero_()
                E.copy_(En)
        self.logger.info(f"[GRAFT] anchor initialization: alpha={alpha} channel={channel} (PCA to {d} dims)")

    # ------------------------------------------------------------------ #
    #  time-gap buckets (Eq. 5) and the RecBole -> left-pad layout        #
    # ------------------------------------------------------------------ #
    def _interval_seq(self, interaction, item_seq):
        """Per-position time-gap bucket ids (B, T) aligned with ``item_seq``, or None."""
        iv = interaction[self.INTERVAL_SEQ] if self.INTERVAL_SEQ in interaction else None
        if iv is None:
            return None
        iv = iv.long()
        T = item_seq.size(1)
        if iv.size(1) < T:
            pad = iv.new_zeros(iv.size(0), T - iv.size(1))
            iv = torch.cat([iv, pad], dim=1)
        elif iv.size(1) > T:
            iv = iv[:, :T]
        return iv.clamp_(0, self.time_n_buckets - 1)

    def _gate_feat(self, intervals):
        """e_time of Eq. 6, or None when the FFN is plain or no time field is present."""
        if self.time_moe_experts <= 1 or intervals is None:
            return None
        return self.E_time_gate(intervals.clamp_max(self.time_n_buckets - 1))

    def _left_pad(self, item_seq, item_seq_len, intervals=None):
        """Roll each RecBole right-padded row so that real items are flush right (left padding).

        After this the most recent item is at column T-1 for every row; the interval tensor is
        rolled with the same index so that it stays aligned.
        """
        B, T = item_seq.shape
        device = item_seq.device
        shift = (T - item_seq_len).clamp(min=0, max=T)
        ar = torch.arange(T, device=device).unsqueeze(0)
        src = (ar - shift.unsqueeze(1)) % T
        lp_seq = torch.gather(item_seq, 1, src)
        lp_iv = torch.gather(intervals, 1, src) if intervals is not None else None
        return lp_seq, lp_iv

    # ------------------------------------------------------------------ #
    #  streams and scores                                                 #
    # ------------------------------------------------------------------ #
    def _proc_stream(self, base, item_seq):
        """Input layer of Eq. 3: z = e + o; x = LN(z + MLP(z)); then input dropout."""
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        pos = self.position_embedding(position_ids)
        x = base + pos
        delta = self.dynamics_mlp(x)
        x = self.fuser_norm(x + delta)
        return self.dropout(x)

    def _stream_id(self, item_seq):
        """ID stream: e = E_id[i]."""
        return self._proc_stream(self.item_embedding(item_seq), item_seq)

    def _stream_vlm(self, item_seq):
        """Content stream: e = phi(v_i) (Eq. 2)."""
        if self.serving_mode and self.serving_feature_mode == "projected":
            e_vlm = self.vlm_projected_bank[item_seq]
        else:
            t = self.vlm_bank[item_seq]                # (B, T, 3, d_v)
            e_vlm = self.proj_text(t[..., 0, :]) + self.proj_image(t[..., 1, :]) + self.proj_mm(t[..., 2, :])
        return self._proc_stream(e_vlm, item_seq)

    def _vlm_item_matrix(self):
        """Phi = [phi(v_1), ..., phi(v_|I|)] (Eq. 2); precomputed in the projected export."""
        if self.serving_mode and self.serving_feature_mode == "projected":
            return self.vlm_projected_bank
        t = self.vlm_bank                              # (N, 3, d_v)
        return self.proj_text(t[:, 0]) + self.proj_image(t[:, 1]) + self.proj_mm(t[:, 2])

    def forward(self, item_seq, item_seq_len, intervals=None):
        """ID-stream readout h_id (B, d)."""
        item_seq, intervals = self._left_pad(item_seq, item_seq_len, intervals)
        gate_feat = self._gate_feat(intervals)
        x = self._stream_id(item_seq)
        return self.trm_encoder(x, gate_feat)

    def _two_stream_scores(self, item_seq, item_seq_len, intervals=None):
        """s = h_id . E_id^T + h_vlm . Phi^T (Eq. 8); both streams share the input layer and encoder.

        Returns ``(logits, h_id)``.
        """
        item_seq, intervals = self._left_pad(item_seq, item_seq_len, intervals)
        gate_feat = self._gate_feat(intervals)
        x_id = self._stream_id(item_seq)
        h_id = self.trm_encoder(x_id, gate_feat)
        s_id = torch.matmul(h_id, self.item_embedding.weight.transpose(0, 1))
        if self.vlm_bank is not None or hasattr(self, "vlm_projected_bank"):
            x_vlm = self._stream_vlm(item_seq)
            h_vlm = self.trm_encoder(x_vlm, gate_feat)
            E_vlm = self._vlm_item_matrix()
            s_vlm = torch.matmul(h_vlm, E_vlm.transpose(0, 1))
        else:
            s_vlm = 0.0
        return s_id + s_vlm, h_id

    _multitower_logits = _two_stream_scores   # research name, used by analysis scripts

    # ------------------------------------------------------------------ #
    #  contrastive attraction (Eq. 15) and the placement control          #
    # ------------------------------------------------------------------ #
    def _draw_negatives(self, n_rows, n_neg, n_it, device):
        if self.heldout_mask.any():
            trained_ids = torch.where(~self.heldout_mask)[0]
            trained_ids = trained_ids[trained_ids != 0]
            draw = torch.randint(0, trained_ids.numel(), (n_rows, n_neg), device=device)
            return trained_ids[draw]
        return torch.randint(1, n_it, (n_rows, n_neg), device=device)

    def _attraction_loss(self, target_id):
        """L_attr of Eq. 15 over the distinct targets of the batch: InfoNCE pull of the normalized
        ID row toward its nearest content neighbour n(i), against R uniform negatives, with
        stop-gradient on positive and negatives, weighted by the coldness gate g_i."""
        E = self.item_embedding.weight
        n_it = E.shape[0]
        items = torch.unique(target_id[target_id != 0])
        if items.numel() < 2:
            return E.new_zeros(())
        g = (torch.sigmoid(-self.attract_gate_c * self.item_logpop[items]) if self.attract_gated
             else torch.ones(items.numel(), device=items.device))
        pos_idx = self.vlm_nbr[items, 0]                              # n(i)
        q = F.normalize(E[items], dim=1)
        pos = F.normalize(E[pos_idx], dim=1)
        neg_idx = self._draw_negatives(items.numel(), self.attract_num_neg, n_it, items.device)
        neg = F.normalize(E[neg_idx], dim=2)
        if self.attract_stop_grad:
            pos = pos.detach()
            neg = neg.detach()
        sim_pos = (q * pos).sum(1, keepdim=True) / self.attract_temp
        sim_neg = torch.bmm(neg, q.unsqueeze(2)).squeeze(2) / self.attract_temp
        logits = torch.cat([sim_pos, sim_neg], dim=1)
        labels = torch.zeros(items.numel(), dtype=torch.long, device=items.device)
        loss = F.cross_entropy(logits, labels, reduction="none")
        return (g * loss).sum() / g.sum().clamp_min(1.0)             # max(sum g, 1)

    def _placement_control_loss(self, target_id):
        """Placement control (Section RQ2): the behavior graph written into the ID table instead of
        the output distribution. Same InfoNCE as Eq. 15 with the top successor as positive,
        stop-gradient, ungated, mean over the distinct targets that have a successor."""
        E = self.item_embedding.weight
        n_it = E.shape[0]
        items = torch.unique(target_id[target_id != 0])
        if items.numel() == 0 or self.trans_nbr.numel() == 0:
            return E.new_zeros(())
        pos_idx = self.trans_nbr[items, 0]
        keep = pos_idx > 0
        items, pos_idx = items[keep], pos_idx[keep]
        if items.numel() < 2:
            return E.new_zeros(())
        q = F.normalize(E[items], dim=1)
        pos = F.normalize(E[pos_idx], dim=1).detach()
        neg_idx = self._draw_negatives(items.numel(), self.attract_num_neg, n_it, items.device)
        neg = F.normalize(E[neg_idx], dim=2).detach()
        sim_pos = (q * pos).sum(1, keepdim=True) / self.attract_temp
        sim_neg = torch.bmm(neg, q.unsqueeze(2)).squeeze(2) / self.attract_temp
        logits = torch.cat([sim_pos, sim_neg], dim=1)
        labels = torch.zeros(items.numel(), dtype=torch.long, device=items.device)
        return F.cross_entropy(logits, labels)

    # ------------------------------------------------------------------ #
    #  training objective (Eq. 21)                                        #
    # ------------------------------------------------------------------ #
    def calculate_loss(self, interaction, return_logits=False):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        intervals = self._interval_seq(interaction, item_seq)

        if self.two_stream:
            logits, _ = self._two_stream_scores(item_seq, item_seq_len, intervals)   # Eq. 8
        else:
            seq_output = self.forward(item_seq, item_seq_len, intervals)
            logits = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))

        if self.heldout_mask.any():
            if self.heldout_mask[pos_items].any():
                raise RuntimeError("held-out item appeared as a training target")
            logits = logits.masked_fill(self.heldout_mask.unsqueeze(0), -torch.inf)

        # plain cross-entropy when neither focal, label smoothing nor successor distillation is on
        if self.focal_gamma <= 0 and self.label_smooth_eps <= 0 and self.succ_weight <= 0:
            L = F.cross_entropy(logits, pos_items)
            if self.attract_weight > 0:
                L = L + self.attract_weight * self._attraction_loss(pos_items)
            if self.placement_control_weight > 0:
                L = L + self.placement_control_weight * self._placement_control_loss(pos_items)
            return (L, logits) if return_logits else L

        logp = torch.log_softmax(logits, dim=-1)                    # log p (B, N)
        logp_t = logp.gather(1, pos_items.view(-1, 1)).squeeze(1)   # log p_{i*}
        m = (pos_items != 0).float()
        fg = self.focal_gamma

        if self.label_smooth_eps > 0:
            # coldness-gated label smoothing, Eqs. 13-14, inside the focal CE of Eq. 9
            kk = self.label_smooth_k
            gc = self.label_smooth_gate_c
            nbr = self.vlm_nbr[pos_items, :kk]                                   # N_m(i*)
            g_nbr = torch.sigmoid(-gc * self.item_logpop[nbr])                   # g_j
            ww = g_nbr * self.vlm_cos[pos_items, :kk].clamp_min(0)              # g_j max(kappa, 0)
            ww = ww / ww.sum(1, keepdim=True).clamp_min(1e-8)                    # w_j (guarded)
            eps_y = self.label_smooth_eps * (1 - torch.sigmoid(-gc * self.item_logpop[pos_items]))  # eps_{i*}
            logp_nbr = logp.gather(1, nbr)
            L_ls = -(eps_y.unsqueeze(1) * ww * logp_nbr).sum(1)
            if fg > 0:
                wfoc = (1.0 - logp_t.exp()).clamp(min=0.0).pow(fg)               # (1 - p_{i*})^gamma
                L_main = -((1.0 - eps_y) * wfoc * logp_t * m).sum() / m.sum().clamp_min(1.0)
            else:
                L_main = -((1.0 - eps_y) * logp_t * m).sum() / m.sum().clamp_min(1.0)
            L_main = L_main + (L_ls * m).sum() / m.sum().clamp_min(1.0)
        else:
            if fg > 0:
                wfoc = (1.0 - logp_t.exp()).clamp(min=0.0).pow(fg)
                L_main = -(wfoc * logp_t * m).sum() / m.sum().clamp_min(1.0)
            else:
                L_main = -(logp_t * m).sum() / m.sum().clamp_min(1.0)

        L = L_main                                                   # L_ce

        if self.succ_weight > 0:
            # successor distillation, Eqs. 18-19, conditioned on the most recent item l
            last = item_seq.gather(1, (item_seq_len - 1).view(-1, 1)).squeeze(1)
            last = last.clamp_min(0)
            snb = self.trans_nbr[last, :self.succ_k]                  # S_k(l)
            scnt = self.trans_cnt[last, :self.succ_k].clamp_min(0).to(logp.dtype)
            if self.succ_temp != 1.0:
                swr = scnt.clamp_min(1e-9).pow(1.0 / self.succ_temp)  # C^(1/T)
                sw = swr / swr.sum(1, keepdim=True).clamp_min(1e-8)   # q(j | l)
            else:
                sw = scnt / scnt.sum(1, keepdim=True).clamp_min(1e-8)
            gc = self.succ_gate_c
            sg = (torch.sigmoid(-gc * self.item_logpop[last]) if gc != 0.0
                  else torch.ones_like(last, dtype=logp.dtype))
            valid = ((snb > 0).any(1) & (last > 0)).to(logp.dtype)
            l_succ = -(sw * logp.gather(1, snb)).sum(1)               # Eq. 19 per prefix
            l_succ = (l_succ * sg * valid).sum() / valid.sum().clamp_min(1.0)
            L = L + self.succ_weight * l_succ

        if self.attract_weight > 0:
            L = L + self.attract_weight * self._attraction_loss(pos_items)
        if self.placement_control_weight > 0:
            L = L + self.placement_control_weight * self._placement_control_loss(pos_items)

        return (L, logits) if return_logits else L

    # ------------------------------------------------------------------ #
    #  inference: Eq. 8, no graph                                         #
    # ------------------------------------------------------------------ #
    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        intervals = self._interval_seq(interaction, item_seq)
        if self.two_stream:
            logits, _ = self._two_stream_scores(item_seq, item_seq_len, intervals)
            return logits.gather(1, test_item.view(-1, 1)).squeeze(1)
        seq_output = self.forward(item_seq, item_seq_len, intervals)
        test_item_emb = self.item_embedding(test_item)
        return torch.mul(seq_output, test_item_emb).sum(dim=1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        intervals = self._interval_seq(interaction, item_seq)
        if self.two_stream:
            logits, _ = self._two_stream_scores(item_seq, item_seq_len, intervals)
            return logits
        seq_output = self.forward(item_seq, item_seq_len, intervals)
        return torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
