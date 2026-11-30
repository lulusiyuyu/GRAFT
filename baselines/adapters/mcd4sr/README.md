# MCD4SR adapter

MCD4SR, run from `Emy-cv/MCD4SR @28b380e7` with a local attention-mask adaptation applied by `baselines/fetch.sh`. The training and evaluation adapters live in this directory.

## Reproduce the Table 3 row

```bash
bash baselines/fetch.sh MCD4SR
for ds in beauty toys games home microlens; do
  python -m baselines.adapters.mcd4sr.prepare_features --config configs/baselines/mcd4sr_$ds.yaml   # CPU
  for s in 42 43 44; do
    CUDA_VISIBLE_DEVICES=<gpu> python -m baselines.adapters.mcd4sr.train    --config configs/baselines/mcd4sr_$ds.yaml --seed $s
    python -m baselines.adapters.mcd4sr.evaluate --config configs/baselines/mcd4sr_$ds.yaml --seed $s   # optional: ranks
  done
done
```

`train.py` writes `baselines/work/mcd4sr/results/<ds>_s<seed>.json`. **The Table 3 numbers are
`test`, the evaluation without history masking**, of the checkpoints trained by this script;
`test_history_masked` is the same checkpoint with the user's history items removed from the
ranking (disclosed in the paper, not used in the table). `evaluate.py` re-computes both on
validation and test and writes per-user test ranks for the paired bootstrap
(`baselines/work/mcd4sr/rank_dumps/`).

Expected test metrics, `test` (no history masking), mean ± sample std over seeds 42-44:

| dataset | R@10 | N@10 | M@10 |
|---|---|---|---|
| Beauty | 0.0826 ± 0.0013 | 0.0470 ± 0.0007 | 0.0362 ± 0.0008 |
| Toys | 0.0917 ± 0.0017 | 0.0518 ± 0.0014 | 0.0396 ± 0.0013 |
| Games | 0.1217 ± 0.0010 | 0.0637 ± 0.0009 | 0.0462 ± 0.0009 |
| Home | 0.0296 ± 0.0002 | 0.0165 ± 0.0004 | 0.0125 ± 0.0005 |
| MicroLens | 0.0823 ± 0.0005 | 0.0456 ± 0.0003 | 0.0344 ± 0.0003 |

With history masking (`test_history_masked`): N@10 Beauty 0.0541, Toys 0.0612, Games 0.0739,
Home 0.0192, MicroLens 0.0498.

Every Table 3 run also writes the uniform summary
`baselines/work/results/mcd4sr_<dataset>_s<seed>.json` (`model`, `dataset`, `seed`, `valid`, `test`)
that `baselines/collect_results.py` averages and compares with Table 3 (smoke runs are
skipped; `test` is the unmasked evaluation).

## What differs from upstream

1. **Data and features.** The shared pre-split atomic files are read directly (item token - 1 =
   MCD4SR's item index). Text and image features are the shared frozen 256-d channels 0 and 1,
   written by `prepare_features.py` in **our item-id order** (row k = item k+1) and checked on 500
   probe items before training. Only this aligned export is released: an earlier export wrote the
   rows in RecBole internal-id order, which amounts to a random permutation of the features.
2. **Attention mask.** The released `MultiHeadAttention` converts its boolean padding mask to an
   additive -inf mask and then hands it to `scaled_dot_product_attention` as a boolean mask, so the
   padding (and causal) mask is lost. The local adaptation supplies a boolean padding and causal mask.
3. **Evaluation.** The padding column is set to -inf before top-k (upstream ranks it too). Upstream
   does not mask history items and neither does our protocol; masking is available only as an
   option (`mask_history`). Metrics are the upstream `evaluate/metrics.py`, full-catalogue top-50.
4. **Width and budget.** d=64 (upstream 256), 256-d features (upstream CLIP-L/14), batch 1024
   (upstream 2048), evaluation batch 512, at most 300 epochs (MicroLens 250) with early stopping on
   validation N@10, patience 10, instead of reporting the best test epoch. All other
   hyperparameters, the optimiser and its per-group learning rates, and the loss
   (ICLA + SIMW + BALW + MOCT) are the upstream defaults (`model.py::model_config`).
5. **Checkpoint selection used the history-masked validation N@10.** Our first adapter masked
   history items in every evaluation, and the paper's runs early-stopped on that masked validation
   metric; the reported test numbers are unmasked. The configs keep `select_mask_history: true` so
   that the same checkpoints are reproduced. Set it to `false` for a fully unmasked protocol.

Verified on CPU: `prepare_features.py` reproduces the feature files byte for byte (Beauty), and
`evaluate.py` on the paper's Beauty seed-42 checkpoint reproduces its validation and test metrics
in both evaluations and both per-user rank files byte for byte.
