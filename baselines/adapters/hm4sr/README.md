# HM4SR adapter

HM4SR (WWW'25), official code `SStarCCat/HM4SR` @ `f1c0a15f`, run under the paper's
protocol for the Table 3 row (seeds 42, 43, 44). The upstream repository has no
license, so it is fetched, not bundled:

```bash
bash baselines/fetch.sh HM4SR      # clone @f1c0a15f + apply baselines/patches/HM4SR.json
```

The patch (+17/-13 in three files, plus one config file) restores numpy>=2 dtype
aliases in the bundled RecBole fork, reads the modality input width from `plm_size`
(256 for our features; upstream hard-codes 768), lets `run_hm4sr.py` take its dataset
from argv, and adds `recbole/properties/quick_start_config/sequential.yaml` (verbatim
from RecBole 1.2.0, MIT), which the fork opens for every sequential model but
upstream does not ship.

## Reproduce

Run from the repository root. Inputs: `data/processed/<name>/` (`id_maps.json`,
`sequences.json`, `splits.json`, `item_meta.parquet`, `vlm_emb.npy`) from `data_prep/`,
plus the raw Amazon-2014 5-core review file (Amazon) or the official MicroLens-1M
`item_feature.parquet` (MicroLens tags). Training needs a GPU: the upstream model
places tensors on `cuda` directly. Pick it with `CUDA_VISIBLE_DEVICES`.

```bash
# 1. prepare (CPU, once per dataset)
python -m baselines.adapters.hm4sr.prepare --dataset beauty --reviews data/raw/amazon2014/reviews_Beauty_5.json.gz
python -m baselines.adapters.hm4sr.prepare --dataset toys   --reviews data/raw/amazon2014/reviews_Toys_and_Games_5.json.gz
python -m baselines.adapters.hm4sr.prepare --dataset games  --reviews data/raw/amazon2014/reviews_Video_Games_5.json.gz
python -m baselines.adapters.hm4sr.prepare --dataset home   --reviews data/raw/amazon2014/reviews_Home_and_Kitchen_5.json.gz
python -m baselines.adapters.hm4sr.prepare --dataset microlens --item_feature data/raw/microlens1m/item_feature.parquet

# 2. train + evaluate (GPU), every dataset, seeds 42 43 44
for s in 42 43 44; do python -m baselines.adapters.hm4sr.train --dataset beauty --seed $s; done

# 3. Table 3 row: mean over seeds, rank-metric check, bootstrap-format rank dumps
python -m baselines.adapters.hm4sr.collect --results_dir baselines/work/hm4sr/results --label hm4sr
```

`train.py` uses `configs/baselines/hm4sr_<dataset>.yaml` (the RecBole config of the
runs: d = 64, 2 layers, 2 heads, dropout 0.5, lr 1e-3, batch 1024, at most 200 epochs,
early stopping on validation NDCG@10 with the official patience 10). Outputs go to
`baselines/work/hm4sr/` (`results/<dataset>_s<seed>.json`, `..._test_ranks.csv`) and a
uniform summary to `baselines/work/results/hm4sr_<dataset>_s<seed>.json`.
`--hidden_size 128|256` reruns the appendix width check; `--grad_ckpt` turns on
activation checkpointing of the three Transformer encoders (the Amazon runs used it to
fit a shared GPU; it is non-reentrant and replays the RNG state, so outputs and
gradients are unchanged; see `baselines/tests/test_hm4sr_athwe.py`).

## Expected test results

| Dataset | seed 42 R@10 / N@10 / M@10 | mean of seeds 42-44 (Table 3) |
|---|---|---|
| Beauty | 0.0768 / 0.0478 / 0.0390 | 0.0792 / 0.0488 / 0.0395 |
| Toys | 0.0847 / 0.0551 / 0.0460 | 0.0862 / 0.0562 / 0.0470 |
| Games | 0.1227 / 0.0673 / 0.0506 | 0.1221 / 0.0679 / 0.0514 |
| Home | 0.0277 / 0.0182 / 0.0153 | 0.0277 / 0.0182 / 0.0153 |
| MicroLens | 0.0785 / 0.0426 / 0.0317 | 0.0780 / 0.0427 / 0.0320 |

Best epochs of the seed-42 runs: Beauty 36, Toys 36, Games 17, Home 37 (of at most 200).

## What differs from upstream, and from the other baselines

- **Features.** The shared frozen 256-d table: channel 0 (text) and 1 (image) of
  `vlm_emb.npy` (Amazon: Qwen3-VL-Embedding-8B; MicroLens: the official BGE-M3 text and
  CLIP-RN50 image features reduced to 256-d by PCA, the same table every other model
  reads). Category labels for HM4SR's attribute loss: the 100 most frequent Amazon
  `category_main` entries / official MicroLens item tags.
- **Row order.** HM4SR looks the tables up by its own RecBole internal item id (first-seen
  order of the `.inter` file). `prepare.py` writes them in that order and checks every
  row; `train.py` re-checks 500 random items before training. (A first version of our
  adapter wrote them in our item-id order, which silently permuted the content
  features; the reported numbers are from the aligned tables.)
- **Split.** HM4SR does not read the shared pre-split files. It gets one `.inter` with the
  same user/item ids and timestamps and splits it with RecBole's own leave-one-out by time
  (`LS: valid_and_test`, `order: TO`). Validation and test targets equal ours for every
  user on Beauty, Toys and MicroLens (`MANIFEST.json`, `split_audit`). Two small
  differences: (1) the `.inter` holds every 5-core interaction, while the shared files keep
  only each user's 50 most recent ones (Beauty 198,502 vs 194,687 interactions), so 153
  Beauty / 118 Toys users with long histories train on earlier items and see one more
  history item at test time; (2) on Games one user has two interactions with the same
  timestamp and RecBole orders them differently.
- **MicroLens has no timestamps**: ordinal positions 1, 2, ... are the time, so every gap is
  1 (`interval_num` = 1, `minmax_num` = (0, 0)).
- **Upstream details kept as is.** The temporal experts (`Temporal_MoE_C.expert`) are
  `nn.Parameter`s held in a Python list, so they are not registered: they keep their
  random initialization and are not saved in checkpoints. At the history/padding boundary
  the time gap is negative and `floor(log2(gap + 1))` is NaN; CUDA casts it to index 0
  (CPU would not), which is one reason the code is GPU-only.
