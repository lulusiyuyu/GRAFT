"""LLM-ESR (NeurIPS'24, SASRec backbone) under the GRAFT protocol.

Runs the patched upstream main.py (baselines/upstream/LLM-ESR, see patches/llm_esr.patch)
in-process from <work_dir>, whose data/<ds>/handled/ folder prepare_data.py has filled,
and writes a result JSON plus per-user test ranks to <work_dir>/results/.

Protocol: full-rank evaluation over all items (PAD and MASK excluded, strict-greater rank,
no history masking), validation NDCG@10 early stopping, test reported once. The paper's
configuration (configs/baselines/llm_esr_<ds>.yaml) turns on the causal-mask fix and the
full-catalogue softmax CE, which validation selected over the official BCE with one sampled
negative on every dataset; the other values are the official ones (d=64, 2 layers, 1 head,
dropout 0.5, lr 1e-3, alpha 0.1, kd similar-user distillation, 10 similar users, cross
attention, frozen LLM embedding, patience 20), with batch 1024 and max_len 50.

  CUDA_VISIBLE_DEVICES=<gpu> python -m baselines.adapters.llm_esr.run_llmesr \
      --config configs/baselines/llm_esr_beauty.yaml --seed 42
"""
import json
import os
import runpy
import sys
import time

from baselines.adapters.summary import write_summary
from baselines.adapters.common import (config_parser, limit_gpu_memory, parse_with_config, pick_device,
                                       resolve, upstream_dir)
from baselines.adapters.llm_esr.prepare_data import LLM_ESR_NAME


def build_argv(a, run_id):
    """Command line handed to the upstream main.py."""
    argv = ["main.py", "--dataset", LLM_ESR_NAME[a.dataset], "--model_name", "llmesr_sasrec",
            "--hidden_size", str(a.hidden_size), "--train_batch_size", str(a.train_batch_size),
            "--lr", str(a.lr), "--max_len", str(a.max_len), "--gpu_id", "0",
            "--num_workers", str(a.num_workers), "--num_train_epochs", str(a.num_train_epochs),
            "--seed", str(a.seed), "--check_path", run_id, "--patience", str(a.patience),
            "--log", "--full_rank", "--user_sim_func", a.user_sim_func, "--alpha", str(a.alpha),
            "--no_anomaly"]
    if a.freeze:
        argv.append("--freeze")
    if a.use_cross_att:
        argv.append("--use_cross_att")
    if a.causal:
        argv.append("--causal")
    if a.ce_loss:
        argv.append("--ce_loss")
    if a.test_only:
        argv.append("--do_test")
    if a.device == "cpu":
        argv.append("--no_cuda")
    return argv


def run_name(a):
    return (f"llmesr_{a.dataset}_s{a.seed}_b{a.train_batch_size}_{'causal' if a.causal else 'release'}"
            + ("_ce" if a.ce_loss else "") + (f"_{a.tag}" if a.tag else ""))


def metrics_from_ranks(r):
    """R/N/M@10 from 0-based strict-greater ranks (one target per user)."""
    import numpy as np

    r = np.asarray(r, dtype=np.int64)
    return {"recall@10": float((r < 10).mean()),
            "ndcg@10": float(np.where(r < 10, 1 / np.log2(r + 2), 0).mean()),
            "mrr@10": float(np.where(r < 10, 1 / (r + 1), 0).mean())}


def main(argv=None):
    ap = config_parser(__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(LLM_ESR_NAME))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="seeds used for the paper (informational)")
    ap.add_argument("--work_dir", default="baselines/work/llm_esr")
    ap.add_argument("--processed_root", default="data/processed", help="only used by prepare_data.py")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--mem_frac", type=float, default=None, help="optional per-process GPU memory cap")
    ap.add_argument("--train_batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--num_train_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--user_sim_func", default="kd")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--freeze", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True)
    ap.add_argument("--use_cross_att", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True)
    ap.add_argument("--causal", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True,
                    help="causal-mask fix (patch); false reproduces the release's leakage")
    ap.add_argument("--ce_loss", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True,
                    help="full-catalogue softmax CE (validation-selected); false = official BCE + 1 negative")
    ap.add_argument("--sim_k", type=int, default=100, help="only used by prepare_data.py")
    ap.add_argument("--pca_dim", type=int, default=64, help="only used by prepare_data.py")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summary_dir", default="baselines/work/results",
                    help="uniform per-run summary for baselines/collect_results.py")
    ap.add_argument("--test_only", action="store_true",
                    help="re-evaluate the saved checkpoint of this run and write per-user ranks")
    a = parse_with_config(ap, argv)

    import numpy as np
    import torch

    dev = pick_device(a.device)
    a.device = dev.type
    limit_gpu_memory(a.mem_frac, dev)
    if dev.type == "cpu":  # the upstream code calls torch.load without map_location
        _tl = torch.load
        torch.load = lambda *x, **k: _tl(*x, **{**k, "map_location": k.get("map_location", "cpu")})

    repo = upstream_dir("LLM-ESR")
    work = resolve(a.work_dir)
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    handled = work / "data" / LLM_ESR_NAME[a.dataset] / "handled"
    if not (handled / "inter.txt").exists():
        raise FileNotFoundError(f"{handled} missing; run baselines.adapters.llm_esr.prepare_data first")
    os.chdir(work)                       # upstream reads ./data, writes ./saved and ./log
    sys.path.insert(0, str(repo))
    run_id = run_name(a)

    import trainers.sequence_trainer as st

    rec = {"valid": [], "test": None}
    _orig_eval = st.SeqTrainer.eval

    def eval_rec(self, epoch=0, test=False):
        self._ties = 0
        res = _orig_eval(self, epoch=epoch, test=test)
        rec["ties_test" if test else "ties_last_valid"] = getattr(self, "_ties", 0)
        keep = {k: float(v) for k, v in res.items()
                if "@" in k and not k.startswith(("Short", "Long", "Tail", "Popular"))}
        if test:
            rec["trainer"] = self
            rec["test"] = keep
            rec["test_groups"] = {k: float(v) for k, v in res.items()
                                  if k.startswith(("Tail", "Popular", "Short", "Long"))}
        else:
            rec["valid"].append((int(epoch), keep))
        return res

    st.SeqTrainer.eval = eval_rec
    t0 = time.time()
    sys.argv = build_argv(a, run_id)
    runpy.run_path(str(repo / "main.py"), run_name="__main__")

    rank_info = None
    tr = rec.get("trainer")
    if tr is not None and hasattr(tr, "_last_pred_rank"):
        users = [u for u in tr.generator.train if len(tr.generator.test[u]) > 0]
        r = tr._last_pred_rank.astype(np.int64)
        tg = tr._last_targets.astype(np.int64)
        assert len(users) == len(r) == len(tg), (len(users), len(r), len(tg))
        assert all(int(t) == int(tr.generator.test[u][0]) for u, t in zip(users, tg))
        path = out / f"{run_id}_test_ranks.csv"
        with open(path, "w") as f:
            f.write("user_token,item_token,rank_at_10,rank_full\n")
            for u, t, k in zip(users, tg, r):
                f.write(f"{u},{t},{k + 1 if k < 10 else 0},{k + 1}\n")
        rank_info = {"path": os.path.relpath(path, work), "rows": len(r), "metrics_from_ranks": metrics_from_ranks(r)}

    if a.test_only:
        payload = {"run_id": run_id, "test_only": True, "test": rec["test"], "rank_dump": rank_info,
                   "users_with_tied_target_score_test": rec.get("ties_test")}
        (out / f"{run_id}_testonly.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print("LLMESR_TESTONLY " + json.dumps(payload, sort_keys=True), flush=True)
        return payload
    best_epoch, best_valid = max(rec["valid"], key=lambda x: x[1]["NDCG@10"]) if rec["valid"] else (-1, None)
    payload = {"model": "LLM-ESR", "run_id": run_id, "dataset": a.dataset, "seed": a.seed,
               "causal_fix": a.causal, "ce_loss": a.ce_loss, "batch_size": a.train_batch_size, "lr": a.lr,
               "epochs_cap": a.num_train_epochs, "patience": a.patience, "epochs_run": len(rec["valid"]),
               "best_epoch": best_epoch, "valid": best_valid, "test": rec["test"], "rank_dump": rank_info,
               "users_with_tied_target_score_test": rec.get("ties_test"), "test_groups": rec.get("test_groups"),
               "argv": sys.argv, "runtime_seconds": time.time() - t0,
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if dev.type == "cuda" else 0}
    (out / f"{run_id}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("LLMESR_RESULT " + json.dumps(payload, sort_keys=True), flush=True)
    lower = lambda d: None if d is None else {k.replace("HR@", "recall@").lower(): v for k, v in d.items()}
    if not a.tag:  # tagged runs (smoke tests, variants) are not Table 3 runs
        write_summary("LLM-ESR", a.dataset, a.seed, lower(best_valid), lower(rec["test"]), a.summary_dir,
                      ce_loss=a.ce_loss, causal_fix=a.causal, best_epoch=best_epoch)
    return payload


if __name__ == "__main__":
    main()
