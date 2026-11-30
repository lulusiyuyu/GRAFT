# GRAFT: Grafting Behavioral and Content Graphs into a Lightweight Pure-Forward Sequential Recommender

GRAFT is a lightweight sequential recommender designed to improve next-item prediction for items with few interactions. During training, it uses a behavioral graph of item transitions and a content graph of related items to guide learning. At inference, it uses precomputed content features to score items in a single forward pass.

## Architecture

[![GRAFT architecture with content-graph supervision, a shared Transformer backbone, and behavior-graph supervision](assets/graft-architecture.png)](assets/graft-architecture.png)

[Download Fig. 3 (PDF)](assets/graft-architecture.pdf)

## Installation

Use Python 3.10. Install PyTorch for your CUDA version, then install the remaining dependencies from this repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -r requirements-extra.txt
```

## Quickstart

Prepare Beauty using the [data guide](data_prep/README.md). It covers the four Amazon-2014 categories and MicroLens-100K, including links to the original data and the Qwen model.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --config_files configs/beauty.yaml --seed 42 --gpu_id=0
```

The runner selects a checkpoint on validation NDCG@10 and reports full-catalogue test metrics. Set `DATASETS` and `SEEDS` to run a subset of the main benchmark.

```bash
DATASETS="beauty toys games home microlens" SEEDS="42 43 44 45" bash scripts/reproduce/run_main.sh
python scripts/reproduce/summarize.py runs/main
```

## Baselines

The [baseline guide](baselines/README.md) documents all 16 models, the exact upstream versions, dataset-specific dependencies, and the evaluation settings. Use the runner below for one model and dataset, or omit the dataset to run all five.

```bash
bash baselines/reproduce_table3.sh --list
bash baselines/reproduce_table3.sh SASRec beauty
python -m baselines.collect_results
```

## Inference

Export your own trained checkpoint for inference. The default export folds the fixed content projections into the item table and removes the training-only graph buffers.

```bash
python -m graft.serving --checkpoint /path/to/checkpoint.pth --out graft-serving.pth
```

## License

GRAFT code is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_LICENSES.md) for baseline implementations and dependencies.
