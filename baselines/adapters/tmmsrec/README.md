# TMMSRec adapter

TMMSRec (TOIS 2026), official code `wangpp0602/TMMSRec @f75f18f`. The official repository is a
standalone SASRec-style implementation. This adapter uses its encoder and feed-forward layers
from the pinned local checkout and supplies the GRAFT data, training, and evaluation protocol.

## Reproduce the Table 3 row

```bash
bash baselines/fetch.sh TMMSRec
python -m baselines.adapters.time_atomic.build --datasets beauty toys games home microlens   # CPU
for ds in beauty toys games home microlens; do
  for s in 42 43 44; do
    CUDA_VISIBLE_DEVICES=<gpu> python -m baselines.adapters.tmmsrec.run_tmmsrec \
        --config configs/baselines/tmmsrec_$ds.yaml --seed $s
  done
done
```

`time_atomic.build` writes the shared atomic rows plus a `timestamp_list` column (asserted
row-for-row identical to `dataset/<ds>/*.inter`) to `baselines/work/time_atomic/`; ATHWE reads the
same files. Results: `baselines/work/tmmsrec/results/tmmsrec_<ds>_s<seed>_lossCE_g1.0.json` (key
`test`) and `..._test_ranks.csv` (0-based strict-greater rank per user).

Expected test metrics, mean ± sample std over seeds 42-44:

| dataset | R@10 | N@10 | M@10 |
|---|---|---|---|
| Beauty | 0.0838 ± 0.0009 | 0.0427 ± 0.0009 | 0.0301 ± 0.0009 |
| Toys | 0.0945 ± 0.0010 | 0.0475 ± 0.0006 | 0.0331 ± 0.0004 |
| Games | 0.1281 ± 0.0011 | 0.0602 ± 0.0006 | 0.0396 ± 0.0004 |
| Home | 0.0291 ± 0.0003 | 0.0143 ± 0.0000 | 0.0097 ± 0.0001 |
| MicroLens | 0.0796 ± 0.0015 | 0.0414 ± 0.0008 | 0.0297 ± 0.0008 |

Every Table 3 run also writes the uniform summary
`baselines/work/results/tmmsrec_<dataset>_s<seed>.json` (`model`, `dataset`, `seed`, `valid`, `test`)
that `baselines/collect_results.py` averages and compares with Table 3 (smoke runs are
skipped).

## What differs from the official code

- P1 data: the shared pre-split rows. Training sequence = validation-row history; validation =
  the second-to-last item; test = the last item from the test-row history.
- P2 full-catalogue ranking (PAD excluded, no history masking), strict-greater rank.
- P3 the official "validation" function replaces the validation target with the **test** item
  (`utils.evaluate_valid`), i.e. it selects the model on test; we select on the validation item.
- P4 d=64 (official 768, tied to its 768-d features, no projection); one bias-free 256->64 linear
  map per content table.
- P5 batch 1024 user sequences per step (official 30).
- P6 TIE asserts d % 6 == 0; for d=64 the six rotation groups are 11,11,11,11,10,10 wide and the
  frequency vector is sliced per group (identical to the official formula when d % 6 == 0; tested).
- B1 the official `log2feats_ROTAPE` calls `getposition(..., method='NP')`, the adapter accepts this keyword and supplies the calendar.
- Loss: validation chose the full-catalogue softmax CE on the augmented training rows over the
  official BCE with one sampled negative per position on all five datasets (seed 42; BCE / CE
  validation N@10: Beauty 0.0295 / 0.0542, Toys 0.0333 / 0.0585, Games 0.0452 / 0.0672,
  Home 0.0090 / 0.0174, MicroLens 0.0290 / 0.0523). `--loss bce` runs the official objective.
- Learning-rate decay: the official ExponentialLR(0.9) is stepped once per epoch; with batch 1024
  an epoch has 34x fewer steps, so gamma was searched in {0.9, 0.98, 1.0} on Beauty validation
  (seed 42, BCE) and 1.0 was used everywhere.
- MicroLens has no timestamps; the ordinal positions k are read as k days (k*86400 s) so that the
  three rotations still encode order.

Kept as in the official code: the (day, year, month) -> (day, hour, month) table swap in
`getposition` (the rotations use year, month, day), the negative sampler excluding only the
user's first training item, Adam(0.9, 0.98), patience 20, only the global image feature.
