# Baselines (Table 3)

This directory provides the 16 baselines of Table 3 and their benchmark configurations. The common protocol uses the same
pre-split leave-one-out files as GRAFT, full-rank evaluation without history masking,
`d = 64`, batch size 1024, at most 50 history items, validation NDCG@10 for early stopping
and checkpoint selection, test evaluated once. Every model is trained with a softmax
cross-entropy over the full catalog plus its own auxiliary losses; for TMMSRec and LLM-ESR,
whose released code uses one-negative binary cross-entropy, validation selected CE on every
dataset. The multimodal baselines read the same frozen 256-d content tables as GRAFT, except
HM4SR on MicroLens, which reads the official MicroLens features. MicroLens has no timestamps,
so the time-aware baselines (HM4SR, ATHWE, TMMSRec) use sequence positions there.

`fetch.sh` downloads the upstream model repositories at fixed commits and applies local adaptations where needed. See [third-party notices](../THIRD_PARTY_LICENSES.md).

| Model | Upstream @ commit | Patch | Our code |
|---|---|---|---|
| GRU4Rec, NARM, SASRec, BERT4Rec, LightSANs | `recbole==1.2.0` | — | configs only |
| MQSA-TED | (GRAFT reimplementation) | — | `adapters/mqsa_ted/` (re-implementation) |
| UniSRec | RUCAIBox/UniSRec @ `05aa5cba` | — | `adapters/unisrec/` |
| TedRec | RUCAIBox/TedRec @ `e6b3cb9e` | `TedRec.json` | registered by `run_recbole.py` |
| LLM-ESR | Applied-Machine-Learning-Lab/LLM-ESR @ `e5dc388` | `llm_esr.patch` | `adapters/llm_esr/` |
| SGP4SR | changhongli1/SGP4SR @ `62e894af` | — | `adapters/sgp4sr/` |
| HM4SR | SStarCCat/HM4SR @ `f1c0a15f` | `HM4SR.json` | `adapters/hm4sr/` |
| MCD4SR | Emy-cv/MCD4SR @ `28b380e7` | `MCD4SR.json` | `adapters/mcd4sr/` |
| DMMD4SR | luweihai/DMMD4SR @ `f5e00a3a` | — | `adapters/dmmd4sr/` |
| ATHWE | lulusiyuyu/ATHWE @ `63e747e0` | — | `adapters/athwe/`, `adapters/time_atomic/` |
| TMMSRec | wangpp0602/TMMSRec @ `f75f18fc` | `TMMSRec.json` | `adapters/tmmsrec/`, `adapters/time_atomic/` |
| WEARec | xhy963319431/WEARec_With_RecBole @ `6dd9786f` | `WEARec.json` | runtime-width adaptation |

## Setup

Run everything from the repository root.

```bash
bash baselines/fetch.sh HM4SR            # optional; the row runner fetches dependencies
```

Install the [main requirements](../README.md#installation) first. ATHWE also needs its [adapter dependencies](adapters/athwe/README.md); HM4SR and ATHWE use the official MicroLens item tags from MicroLens-1M for the MicroLens-100K benchmark. Set `MICROLENS_ITEM_FEATURE` for the HM4SR runner if the tag file uses a different path.

The data come from [data preparation](../data_prep/README.md): `dataset/<ds>/` must hold the
atomic files `<ds>.{train,valid,test}.inter`, `vlm_emb_recbole.npy`, `rb2our_itemid.npy`,
`our2rb_itemid.npy` and `trans_{nbr,cnt}_recbole.npy`, and `data/processed/<ds>/` the
preprocessed sequences, timestamps and `vlm_emb.npy`. Dataset names: `beauty`, `toys2014`,
`games2014`, `home2014`, `microlens100k` (configs use the short names `beauty`, `toys`, `games`,
`home`, `microlens`).

Pick the GPU with `CUDA_VISIBLE_DEVICES`; no script takes a GPU index. All outputs go to
`baselines/work/` (git-ignored).

## Reproducing a Table 3 row

One command per baseline; it runs the preparation steps, then every dataset and every seed
used in the paper, and prints the means next to the published values:

```bash
bash baselines/reproduce_table3.sh SASRec          # or any other name in the table below
bash baselines/reproduce_table3.sh HM4SR beauty    # restrict to some datasets
python -m baselines.collect_results                # all finished runs vs Table 3
```

Seeds (Appendix, Table of seeds): WEARec 42-45; SGP4SR, HM4SR, MCD4SR, DMMD4SR, ATHWE,
TMMSRec and LLM-ESR 42-44; the classic models, MQSA-TED, UniSRec and TedRec seed 42 on the
Amazon datasets and 42-44 on MicroLens.

What `reproduce_table3.sh` runs, per model (`<ds>` = short dataset name, `<s>` = seed):

| Model | Preparation (once) | Training + test, per dataset and seed | Details |
|---|---|---|---|
| GRU4Rec, NARM, SASRec, BERT4Rec, LightSANs, MQSA-TED, SGP4SR, WEARec | — | `python -m baselines.run_recbole --config configs/baselines/<model>_<ds>.yaml --seed <s>` | this file |
| UniSRec, TedRec | `python -m baselines.adapters.unisrec.make_plm_feat` | same as above | this file |
| DMMD4SR | `python -m baselines.adapters.dmmd4sr.prepare_features beauty toys2014 games2014 home2014 microlens100k` | same as above | this file |
| LLM-ESR | `python -m baselines.adapters.llm_esr.prepare_data --config configs/baselines/llm_esr_<ds>.yaml` | `python -m baselines.adapters.llm_esr.run_llmesr --config configs/baselines/llm_esr_<ds>.yaml --seed <s>` | `adapters/llm_esr/README.md` |
| MCD4SR | `python -m baselines.adapters.mcd4sr.prepare_features --config configs/baselines/mcd4sr_<ds>.yaml` | `python -m baselines.adapters.mcd4sr.train --config configs/baselines/mcd4sr_<ds>.yaml --seed <s>` | `adapters/mcd4sr/README.md` |
| HM4SR | `python -m baselines.adapters.hm4sr.prepare --dataset <ds> --reviews <raw reviews>` (MicroLens: `--item_feature`) | `python -m baselines.adapters.hm4sr.train --dataset <ds> --seed <s>` | `adapters/hm4sr/README.md` |
| ATHWE | `python -m baselines.adapters.time_atomic.build --datasets <ds>` | `python -m baselines.adapters.athwe.run_athwe --config configs/baselines/athwe_<ds>.yaml --seed <s>` | `adapters/athwe/README.md` |
| TMMSRec | `python -m baselines.adapters.time_atomic.build --datasets <ds>` | `python -m baselines.adapters.tmmsrec.run_tmmsrec --config configs/baselines/tmmsrec_<ds>.yaml --seed <s>` | `adapters/tmmsrec/README.md` |

Every run writes `baselines/work/results/<model>_<ds>_s<seed>.json`. The collector averages completed seeds and reports the corresponding main-table values.

### What we changed in the RecBole-hosted baselines

- **MQSA-TED** (GRAFT reimplementation) is our re-implementation of the paper's MQSA encoder and
  transition-aware embedding distillation; the teacher is the training-only successor graph
  `trans_{nbr,cnt}_recbole.npy` that GRAFT also reads (`ted_weight 0.3`, `ted_tau 0.1`, `ted_k 10`).
- **UniSRec / TedRec** read the frozen 256-d text channel (`<ds>.feat1CLS`) instead of their
  768-d BERT features (`plm_size 256`, adaptor `[256, 64]`). UniSRec trains its
  `transductive_ft` stage from scratch (no pre-trained checkpoint exists for these datasets).
  TedRec's patch slices two position-sized parameters to the runtime history width (the
  benchmark files pad to 49 when `MAX_ITEM_LIST_LENGTH` is 50).
- **WEARec**: the same runtime-width slicing, applied at load time (`adapters/wearec/compat.py`).
  Per-dataset `alpha` / heads (selected on validation): Beauty 0.2 / 8, Toys, Home and MicroLens
  0.3 / 4, Games 0.7 / 4.
- **SGP4SR** reads the shared text/image tables and builds its co-occurrence graph from each
  user's longest training row; see `adapters/sgp4sr/sgp4sr.py` for the re-stated methods.
- **DMMD4SR** runs the upstream network inside a RecBole model with full-catalog CE over the
  real items (the upstream extra mask item is excluded from the softmax).
- Classic and text models: 150 epochs with patience 30 on Amazon, 80 with patience 10 on MicroLens
  (as logged); the multimodal models' budgets are in their configs.

## Configs

`configs/baselines/<model>_<dataset>.yaml`, one file per Table 3 cell group (16 models x 5
datasets). For the eleven RecBole-hosted models the file is the complete RecBole
configuration; its values were read from the effective configuration printed in the training
log of every paper run, and `baselines/tests/test_recbole_harness.py` checks the protocol
invariants. For the other five the keys are the adapter's command-line options (the YAML sets
the defaults, command-line flags override). Each file's header names its provenance.

## Optional local rank output

To compute per-user ranks from your own seed-42 checkpoint for a RecBole-hosted model:

```bash
python -m baselines.rank_dump_recbole --checkpoint baselines/work/recbole/sgp4sr/beauty/s42/SGP4SR-*.pth \
    --out baselines/work/ranks/sgp4sr_beauty_s42.json --rank_out baselines/work/ranks/sgp4sr_beauty_s42.csv
```

The other adapters write their rank files during the test pass (see their READMEs).

## Tests

```bash
python -m pytest -q baselines/tests      # CPU only; synthetic data; adapters that require an upstream checkout skip if it is missing
```
