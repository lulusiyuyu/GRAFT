#!/usr/bin/env python3
"""TMMSRec (TOIS'26, official code wangpp0602/TMMSRec @f75f18f) under the GRAFT protocol.

The official repository is a standalone SASRec-style script (main.py / model.py / TIE.py /
utils.py). This file keeps the official model, loss, sampler, optimiser and schedule, and
replaces only what the protocol requires. Every change is listed here and in README.md.

Protocol changes
  P1 data: our benchmark pre-split rows (<time_atomic_root>/<ds>/<ds>.{train,valid,test}.inter,
     which baselines.adapters.time_atomic.build asserted identical to the shared atomic files, plus the history
     timestamps). Train sequence of a user = the validation-row history (= all but the last
     two interactions, at most 50); validation = predict the 2nd-last item from it; test =
     predict the last item from the test-row history (train + validation item).
  P2 evaluation: full-catalogue ranking of every item (pad excluded, no history masking),
     R/N/M@{5,10,20}; the official script ranks the target among all items too, but
  P3 its "validation" function overwrites the validation target with the TEST item
     (utils.evaluate_valid: `item_idx = [test[u][0][0]]`), i.e. model selection on test.
     We select on the real validation item.
  P4 width d = 64 (official 768). TMMSRec feeds the raw 768-d text / image features into the
     SAME Transformer as the 768-d ID embeddings (no projection). Our
     shared frozen features are 256-d, so each content table gets one bias-free linear map
     256 -> 64 (the usual adapter of HM4SR/ATHWE/MCD4SR), applied to history and candidates.
  P5 batch size 1024 user sequences per step (official 30) - protocol value.
  P6 TIE asserts d % 6 == 0; for d = 64 the six rotation groups have 11,11,11,11,10,10 dims,
     so the frequency vector is sliced to each group's width (identical to the official
     formula whenever d % 6 == 0).
Bug fixes needed to run at all
  B1 model.log2feats_ROTAPE calls self.getposition(..., method='NP'), which getposition does
     not accept (TypeError); the adapter accepts it and supplies the precomputed calendar.
Faithfully kept quirks
  K1 getposition stores (day, year, month) into (day_table, hour_table, month_table) and calls
     TIE(seqs, hour_table, month_table, day_table): the three rotations use year, month, day.
  K2 the negative sampler excludes only the user's FIRST training item (set(user_train[u][0])).
  K3 Adam(lr 1e-3, betas (0.9, 0.98)), ExponentialLR(0.9) stepped at the start of every epoch,
     an epoch = len(users)//batch_size random user draws, patience 20 on validation NDCG@10.
  K4 Only the "global" image feature is used (the official local 9x768 features are loaded
     but never used in forward).
MicroLens has no timestamps; its ordinal positions k are read as k days (k*86400 s) so that
TIE still encodes the order (read literally as seconds, every date would be 1970-01-01).
Speed: the per-timestamp Python datetime loop is replaced by a vectorised numpy conversion
with identical values.
"""
from functools import lru_cache
import json
import math
import random
import runpy
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from baselines.adapters.summary import write_summary
from baselines.adapters.common import (DATASETS, config_parser, limit_gpu_memory, parse_with_config, pick_device,
                                       processed_name, recbole_name, resolve, upstream_dir)

ARGS = None   # set by main(); the helpers below read it as the original script did
DEV = None


def str2bool(s):
    return str(s).lower() in ("1", "true", "yes")


def build_parser():
    ap = config_parser(__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="seeds used for the paper (informational)")
    ap.add_argument("--time_atomic_root", default="baselines/work/time_atomic",
                    help="output of baselines.adapters.time_atomic.build")
    ap.add_argument("--processed_root", default="data/processed")
    ap.add_argument("--work_dir", default="baselines/work/tmmsrec")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mem_frac", type=float, default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.9, help="ExponentialLR decay per epoch (official 0.9)")
    ap.add_argument("--num_blocks", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--maxlen", type=int, default=50)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--max_epochs", type=int, default=400)
    ap.add_argument("--eval_bs", type=int, default=1024)
    ap.add_argument("--tag", default="")
    ap.add_argument("--summary_dir", default="baselines/work/results",
                    help="uniform per-run summary for baselines/collect_results.py (not written for smoke runs)")
    ap.add_argument("--no_ranks", action="store_true")
    ap.add_argument("--smoke_users", type=int, default=0, help="CPU smoke test: subsample users")
    ap.add_argument("--loss", default="bce", choices=["bce", "ce"],
                    help="bce = official (one sampled negative per position); ce = softmax CE over the full "
                         "catalogue on the augmented train rows (validation selected ce on every dataset)")
    return ap


# ----------------------------------------------------------------------------- data
def ymd(ts, ordinal):
    """official convert_unix_to_datetime -> (day, month, year); 0 stays 0 (padding)."""
    ts = np.asarray(ts, dtype=np.int64)
    sec = ts * 86400 if ordinal else ts
    d64 = sec.astype("datetime64[s]")
    year = d64.astype("datetime64[Y]").astype(np.int64) + 1970
    month = d64.astype("datetime64[M]").astype(np.int64) % 12 + 1
    day = (d64.astype("datetime64[D]") - d64.astype("datetime64[M]")).astype(np.int64) + 1
    z = ts == 0
    return np.where(z, 0, day), np.where(z, 0, month), np.where(z, 0, year)


def read_rows(ds, split):
    rows = []
    rb = recbole_name(ds)
    with open(resolve(ARGS.time_atomic_root) / rb / f"{rb}.{split}.inter") as f:
        head = next(f).rstrip("\n").split("\t")
        assert head[:4] == ["user_id:token", "item_id_list:token_seq", "timestamp_list:float_seq", "item_id:token"]
        for line in f:
            p = line.rstrip("\n").split("\t")
            rows.append((int(p[0]), [int(x) for x in p[1].split()], [int(float(x)) for x in p[2].split()], int(p[3])))
    return rows


def left_pad(seq, L):
    a = np.zeros(L, dtype=np.int64)
    s = seq[-L:]
    if len(s):
        a[L - len(s):] = s
    return a


class Data:
    def __init__(self, ds, L):
        ordinal = recbole_name(ds) == "microlens100k"
        valid, test = read_rows(ds, "valid"), read_rows(ds, "test")
        if ARGS.smoke_users:
            valid, test = valid[:ARGS.smoke_users], test[:ARGS.smoke_users]
        assert [r[0] for r in valid] == [r[0] for r in test]
        vlm = np.load(resolve(ARGS.processed_root) / processed_name(ds) / "vlm_emb.npy")
        assert np.allclose(vlm[0], 0)
        self.n_items = vlm.shape[0] - 1
        self.text = torch.from_numpy(vlm[:, 0].astype(np.float32))
        self.image = torch.from_numpy(vlm[:, 1].astype(np.float32))
        n = len(valid)
        self.users = np.array([r[0] for r in valid])

        def block(rows):
            it = np.stack([left_pad(r[1], L) for r in rows])
            ts = np.stack([left_pad(r[2], L) for r in rows])
            ts[it == 0] = 0
            d, m, y = ymd(ts, ordinal)
            return it, np.stack([d, m, y], -1), np.array([r[3] for r in rows])

        self.valid = block(valid)
        self.test = block(test)
        self.train_rows = None
        if ARGS.loss == "ce":
            tr = read_rows(ds, "train")
            if ARGS.smoke_users:
                tr = tr[: 20 * ARGS.smoke_users]
            self.train_rows = block(tr)
        # training: per user, seq = train[:-1], pos = train[1:] (official sampler), train = valid history
        seq_it, seq_t, pos, first = [], [], [], []
        for r in valid:
            items, ts = r[1], r[2]
            seq_it.append(left_pad(items[:-1], L))
            seq_t.append(left_pad(ts[:-1], L))
            pos.append(left_pad(items[1:], L))
            first.append(items[0])
        self.tr_it, self.tr_pos = np.stack(seq_it), np.stack(pos)
        ts = np.stack(seq_t)
        ts[self.tr_it == 0] = 0
        d, m, y = ymd(ts, ordinal)
        self.tr_t = np.stack([d, m, y], -1)
        self.first = np.array(first)
        self.trainable = np.array([len(r[1]) > 1 for r in valid])  # official: skip len(train) <= 1
        assert self.tr_it.max() <= self.n_items and self.valid[2].max() <= self.n_items
        print(f"[data] {recbole_name(ds)}: users={n} items={self.n_items} trainable={int(self.trainable.sum())}", flush=True)

    def sample(self, rng, bs):
        cand = np.flatnonzero(self.trainable)
        u = cand[rng.integers(0, len(cand), bs)]
        seq, t, pos = self.tr_it[u], self.tr_t[u], self.tr_pos[u]
        neg = rng.integers(1, self.n_items + 1, pos.shape)
        bad = neg == self.first[u][:, None]
        while bad.any():  # official random_neq(1, itemnum+1, set(user_train[u][0]))
            neg[bad] = rng.integers(1, self.n_items + 1, int(bad.sum()))
            bad = neg == self.first[u][:, None]
        neg[pos == 0] = 0
        return seq, t, pos, neg


# ---------------------------------------------------------------------------- model
@lru_cache(maxsize=1)
def official_model():
    """Load the pinned model from the reader's local checkout."""
    checkout = upstream_dir("TMMSRec")
    sys.path.insert(0, str(checkout))
    previous_tie = sys.modules.pop("TIE", None)
    try:
        return runpy.run_path(str(checkout / "model.py"))
    finally:
        sys.path.pop(0)
        sys.modules.pop("TIE", None)
        if previous_tie is not None:
            sys.modules["TIE"] = previous_tie


class TIE(nn.Module):  # Calendar rotations with variable group widths (P6)
    def __init__(self, d):
        super().__init__()
        self.register_buffer("theta", torch.exp(torch.arange(0, d, 6).float() * -(math.log(10000.0) / d)))
        self.drop = nn.Dropout(p=0.2)

    def forward(self, x, t_d, t_m, t_h):
        xs = [x[..., k::6] for k in range(6)]
        th = self.theta

        def cs(t, w):
            p = t.unsqueeze(-1) * th[:w]
            return torch.cos(p), torch.sin(p)

        cd, sd = cs(t_d, xs[0].shape[-1])
        cm, sm = cs(t_m, xs[2].shape[-1])
        ch, sh = cs(t_h, xs[4].shape[-1])
        x1, x2, x3, x4, x5, x6 = xs
        out = torch.cat([x1 * cd + x2 * sd, x2 * cd - x1 * sd,
                         x3 * cm + x4 * sm, x4 * cm - x3 * sm,
                         x5 * ch + x6 * sh, x6 * ch - x5 * sh], dim=-1)
        return self.drop(out)


class TMMSRec(nn.Module):
    def __init__(self, text, image, n_items, a):
        super().__init__()
        h = a.hidden
        upstream = official_model()
        self.encode_history = upstream["TMMSRec"].log2feats_ROTAPE
        feed_forward = upstream["PointWiseFeedForward"]
        self.register_buffer("text", text)
        self.register_buffer("image", image)
        self.t_proj = nn.Linear(text.shape[1], h, bias=False)   # P4
        self.v_proj = nn.Linear(image.shape[1], h, bias=False)  # P4
        self.item_emb = nn.Embedding(n_items + 1, h, padding_idx=0)
        self.emb_dropout = nn.Dropout(p=a.dropout)
        self.rotape = TIE(h)
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        self.last_layernorm = nn.LayerNorm(h, eps=1e-8)
        for _ in range(a.num_blocks):
            self.attention_layernorms.append(nn.LayerNorm(h, eps=1e-8))
            self.attention_layers.append(nn.MultiheadAttention(h, a.num_heads, a.dropout))
            self.forward_layernorms.append(nn.LayerNorm(h, eps=1e-8))
            self.forward_layers.append(feed_forward(h, a.dropout))

    def embed(self, ids):
        return self.item_emb(ids), self.t_proj(self.text[ids]), self.v_proj(self.image[ids])

    def getposition(self, embeddings, history, method=None):
        # Upstream calls getposition with a legacy keyword. The calendar is supplied
        # by our data adapter, which preserves the original year/month/day ordering.
        day, month, year = history[..., 1:].float().unbind(dim=-1)
        return embeddings + self.rotape(embeddings, year, month, day)

    def users(self, item_seqs, tdm):
        self.dev = item_seqs.device
        history = torch.cat((item_seqs.unsqueeze(-1), tdm), dim=-1)
        return tuple(self.encode_history(self, history, values) for values in self.embed(item_seqs))

    def forward(self, item_seqs, tdm, pos, neg):
        iu, tu, vu = self.users(item_seqs, tdm)
        ip, tp, vp = self.embed(pos)
        ineg, tneg, vneg = self.embed(neg)
        pos_logits = (iu * ip).sum(-1) + (vu * vp).sum(-1) + (tu * tp).sum(-1)
        neg_logits = (iu * ineg).sum(-1) + (vu * vneg).sum(-1) + (tu * tneg).sum(-1)
        return pos_logits, neg_logits

    def full_scores(self, item_seqs, tdm):
        iu, tu, vu = self.users(item_seqs, tdm)
        iu, tu, vu = iu[:, -1], tu[:, -1], vu[:, -1]
        return iu @ self.item_emb.weight.T + vu @ self.v_proj(self.image).T + tu @ self.t_proj(self.text).T


# ------------------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(model, block, bs, want_ranks=False):
    model.eval()
    it, tdm, tgt = block
    ranks, ties = [], 0
    for s in range(0, len(it), bs):
        x = torch.from_numpy(it[s:s + bs]).to(DEV)
        t = torch.from_numpy(tdm[s:s + bs]).to(DEV)
        y = torch.from_numpy(tgt[s:s + bs]).to(DEV)
        sc = model.full_scores(x, t)
        sc[:, 0] = -float("inf")
        ts = sc.gather(1, y[:, None])
        ranks.append((sc > ts).sum(1).cpu())
        ties += int(((sc == ts).sum(1) > 1).sum())  # users whose target score is tied with another item
    r = torch.cat(ranks).numpy()
    out = {"users_with_tied_target_score": ties}
    for k in (5, 10, 20):
        hit = r < k
        out[f"recall@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float(np.where(hit, 1 / np.log2(r + 2), 0).mean())
        out[f"mrr@{k}"] = float(np.where(hit, 1 / (r + 1), 0).mean())
    model.train()
    return (out, r) if want_ranks else out


def main(argv=None):
    global ARGS, DEV
    ARGS = a = parse_with_config(build_parser(), argv)
    DEV = pick_device(a.device)
    limit_gpu_memory(a.mem_frac, DEV)
    work = resolve(a.work_dir)
    RESULTS = work / "results"
    CKPT = work / "checkpoints"
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    rng = np.random.default_rng(a.seed)
    run_id = f"tmmsrec_{recbole_name(a.dataset)}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (CKPT / run_id).mkdir(parents=True, exist_ok=True)
    ck = CKPT / run_id / "best.pt"
    data = Data(a.dataset, a.maxlen)
    model = TMMSRec(data.text, data.image, data.n_items, a).to(DEV)
    for name, p in model.named_parameters():  # official init: xavier_normal_ where possible
        try:
            nn.init.xavier_normal_(p.data)
        except Exception:
            pass
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.train()
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=a.gamma)
    num_batch = len(data.users) // a.batch_size
    best, best_epoch, best_valid, stale = -1.0, -1, None, 0
    t0 = time.time()
    for epoch in range(1, a.max_epochs + 1):
        sched.step()  # official: stepped before each epoch's updates
        te = time.time()
        loss_sum = 0.0
        if a.loss == "ce":  # loss-sensitivity variant (not the official objective)
            it_tr, tdm_tr, y_tr = data.train_rows
            perm = rng.permutation(len(it_tr))
            nb = 0
            for s in range(0, len(perm), a.batch_size):
                idx_b = perm[s:s + a.batch_size]
                x = torch.from_numpy(it_tr[idx_b]).to(DEV)
                t = torch.from_numpy(tdm_tr[idx_b]).to(DEV)
                y = torch.from_numpy(y_tr[idx_b]).to(DEV)
                sc = model.full_scores(x, t)
                sc[:, 0] = -float("inf")
                loss = nn.functional.cross_entropy(sc, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += float(loss)
                nb += 1
            num_batch_eff = nb
        for _ in range(num_batch if a.loss == "bce" else 0):
            seq, tdm, pos, neg = data.sample(rng, a.batch_size)
            seq, tdm = torch.from_numpy(seq).to(DEV), torch.from_numpy(tdm).to(DEV)
            pos, neg = torch.from_numpy(pos).to(DEV), torch.from_numpy(neg).to(DEV)
            pl, nl = model(seq, tdm, pos, neg)
            opt.zero_grad()
            idx = pos != 0
            loss = bce(pl[idx], torch.ones_like(pl[idx])) + bce(nl[idx], torch.zeros_like(nl[idx]))
            loss.backward()
            opt.step()
            loss_sum += float(loss)
        v = evaluate(model, data.valid, a.eval_bs)
        print(f"epoch {epoch} lr={opt.param_groups[0]['lr']:.2e} loss={loss_sum / max(num_batch if a.loss == 'bce' else num_batch_eff, 1):.4f} "
              f"valid N@10={v['ndcg@10']:.5f} R@10={v['recall@10']:.5f} ({time.time() - te:.1f}s)", flush=True)
        if v["ndcg@10"] > best:
            best, best_epoch, best_valid, stale = v["ndcg@10"], epoch, v, 0
            torch.save(model.state_dict(), ck)
        else:
            stale += 1
            if stale >= a.patience:
                break
    model.load_state_dict(torch.load(ck, map_location=DEV))
    test, ranks = evaluate(model, data.test, a.eval_bs, want_ranks=True)
    if not a.no_ranks:
        with open(RESULTS / f"{run_id}_test_ranks.csv", "w") as f:
            f.write("user_token,item_token,rank\n")
            for u, i, r in zip(data.users, data.test[2], ranks):
                f.write(f"{u},{i},{int(r)}\n")
    payload = {"model": "TMMSRec", "source": "wangpp0602/TMMSRec@f75f18f (official) + run_tmmsrec.py adapter",
               "dataset": recbole_name(a.dataset), "seed": a.seed, "tag": a.tag, "args": vars(a),
               "params_trainable": n_params, "best_epoch": best_epoch, "epochs_run": epoch,
               "valid": best_valid, "test": test, "runtime_seconds": time.time() - t0,
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if DEV.type == "cuda" else 0}
    (RESULTS / f"{run_id}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("TMMSREC_RESULT " + json.dumps(payload, sort_keys=True), flush=True)
    if not a.smoke_users:
        write_summary("TMMSRec", a.dataset, a.seed, best_valid, test, a.summary_dir, loss=a.loss, best_epoch=best_epoch)
    return payload


if __name__ == "__main__":
    main()
