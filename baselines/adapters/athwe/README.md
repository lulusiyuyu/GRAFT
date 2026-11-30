# ATHWE adapter

ATHWE (TOIS'26), official code `lulusiyuyu/ATHWE` @ `63e747e`, run under the paper's
protocol for the Table 3 row (seeds 42, 43, 44). The repository has no license; it is
fetched, not bundled, and used **unmodified** (all adaptations are in `run_athwe.py`):

```bash
bash baselines/fetch.sh ATHWE
pip install -r baselines/adapters/athwe/requirements.txt   # pytorch_wavelets, scikit-learn-extra
```

## Reproduce

From the repository root; needs the shared atomic files in `dataset/<name>/` (with
`vlm_emb_recbole.npy`) and `data/processed/<name>/` from `data_prep/`. MicroLens also
needs the official MicroLens-1M `item_feature.parquet` (item tags). Training needs a GPU
(the upstream code places tensors on `cuda`); pick it with `CUDA_VISIBLE_DEVICES`.

```bash
# 1. time-stamped copy of the shared pre-split files (CPU, once; also used by TMMSRec)
python -m baselines.adapters.time_atomic.build --datasets beauty toys games home microlens

# 2. train + evaluate, seeds 42 43 44 (repeat for toys, games, home, microlens)
for s in 42 43 44; do
  python -m baselines.adapters.athwe.run_athwe --config configs/baselines/athwe_beauty.yaml --seed $s
done

# 3. Table 3 row (mean over seeds), rank-metric check, bootstrap-format rank dumps
python -m baselines.adapters.hm4sr.collect --results_dir baselines/work/athwe/results --label athwe
```

`configs/baselines/athwe_<dataset>.yaml` holds the arguments of the runs. The model
hyperparameters are the official `config/data.yaml` + `config/Home_and_Kitchen.yaml`
(the only dataset config upstream ships) unchanged: d = 64, 2 layers, 2 heads, dropout
0.5, lr 1e-3, batch 1024, 8 routed experts top-6 + 1 shared, time scale 1.5e7, 100
K-medoids clusters, wavelet J = 4, diversity weight 0.9. The epoch cap is raised from the
official 20 (far from converged; the seed-42 best epochs are 82-159) to 200, and
validation NDCG@10 with the official patience 30 decides when to stop. Outputs:
`baselines/work/athwe/results/<dataset>_s<seed>.json`, `..._test_ranks.csv`, and the uniform
summary `baselines/work/results/athwe_<dataset>_s<seed>.json`. `--grad_ckpt` turns on
activation checkpointing of the three encoders (memory only; the paper runs used it).

## Expected test results

| Dataset | seed 42 R@10 / N@10 / M@10 | mean of seeds 42-44 (Table 3) |
|---|---|---|
| Beauty | 0.0796 / 0.0479 / 0.0382 | 0.0804 / 0.0482 / 0.0383 |
| Toys | 0.0880 / 0.0546 / 0.0444 | 0.0887 / 0.0550 / 0.0447 |
| Games | 0.1250 / 0.0691 / 0.0521 | 0.1247 / 0.0688 / 0.0519 |
| Home | 0.0283 / 0.0178 / 0.0146 | 0.0293 / 0.0182 / 0.0149 |
| MicroLens | 0.0844 / 0.0462 / 0.0346 | 0.0859 / 0.0468 / 0.0349 |

## Category labels: a known difference from the logged runs

ATHWE's attribute loss uses a multi-hot table of the 100 most frequent Amazon categories
(MicroLens: item tags). The logged runs took this table from the HM4SR adapter's
`cat.pt`. That file was re-ordered to HM4SR's internal item ids while the ATHWE runs were
starting, and the ATHWE adapter kept reading it as if it were in our item-id order. As a
result, of the 15 runs behind the Table 3 row, **Beauty seed 42 and the three MicroLens
runs used correctly aligned labels, and the other 11 Amazon runs (Beauty 43/44, Toys,
Games and Home 42-44) used category labels permuted across items.** Text and image
features were aligned in every run (checked against `vlm_emb_recbole.npy`).

This release builds the table itself (`baselines/adapters/hm4sr/categories.py`) and aligns
it by default, so a fresh run is the corrected protocol and may differ slightly from the
logged numbers. To reproduce the logged runs exactly, prepare HM4SR first and pass its
table:

```bash
python -m baselines.adapters.athwe.run_athwe --config configs/baselines/athwe_toys.yaml --seed 42 \
    --legacy_category_table baselines/work/hm4sr/dataset/toys2014/cat.pt
```

(checked on CPU: with this flag the tables equal those of the logged runs on all four
Amazon datasets; without it the MicroLens table equals the logged one).

## Other adaptations (all in `run_athwe.py`)

1. The official text/image projections are `nn.Linear(768, d)`; our features are 256-d, so
   the input width is taken from the table (created, as upstream, after
   `apply(_init_weights)`, i.e. with PyTorch's default init).
2. The history is right-padded to `MAX_ITEM_LIST_LENGTH` = 50 before the forward pass, as
   RecBole's native augmentation (the official data path) does: the wavelet module (db4,
   J = 4) needs an even length and our pre-split files are 47-49 wide.
3. numpy-2 aliases are restored before the bundled RecBole fork loads.

Upstream details kept as is: the shared/routed experts of `SparseMOE` are `nn.Parameter`s in
a Python list, so they are not registered, not optimized, and keep their random
initialization; the TCL mask count `floor(beta * 1) = floor(0.2) = 0`, so TCL contrasts two
dropout views of the same sequence. MicroLens has no timestamps: ordinal positions are the
time.
