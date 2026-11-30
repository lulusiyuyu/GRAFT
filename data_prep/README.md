# Data preparation

Run these commands from the repository root after installing the dependencies in the [project README](../README.md#installation). Obtain Amazon-2014 and MicroLens from the providers and follow their terms. The local outputs under `data/` and `dataset/` are built by the scripts below.

## Amazon-2014

Download the 5-core review JSON and metadata JSON for Beauty, Toys and Games, Video Games, and Home and Kitchen from the [Amazon-2014 dataset page](https://jmcauley.ucsd.edu/data/amazon/). Put the files in `data/raw/amazon2014/`.

Download the official [Qwen3-VL-Embedding-8B model](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) at the revision used for the experiments. The model is used for offline feature extraction.

```bash
hf download Qwen/Qwen3-VL-Embedding-8B --revision 2c4565515e0f265c6511776e7193b22c0968ddc7
```

The example below prepares Beauty. Use the corresponding names for the other categories.

| Category suffix | Processed directory name | RecBole dataset name |
|---|---|---|
| Beauty | beauty2014 | beauty |
| Toys_and_Games | toys2014 | toys2014 |
| Video_Games | games2014 | games2014 |
| Home_and_Kitchen | home2014 | home2014 |

```bash
CATEGORY=Beauty
PROCESSED=beauty2014
DATASET=beauty
python data_prep/amazon2014.py --dataset "$PROCESSED" --out data/processed \
  --reviews "data/raw/amazon2014/reviews_${CATEGORY}_5.json.gz" \
  --meta "data/raw/amazon2014/meta_${CATEGORY}.json.gz"
python data_prep/download_images.py --processed_dir "data/processed/$PROCESSED"
python data_prep/extract_qwen3vl.py --processed_dir "data/processed/$PROCESSED" --device cuda
python data_prep/build_graphs.py --processed_dir "data/processed/$PROCESSED" --device cuda
python data_prep/build_atomic.py --dataset "$DATASET" --src_dir "data/processed/$PROCESSED" --out_dir dataset --meta_dir data
```

Some original product-image URLs have expired, so the extractor falls back to the item's text when its image is missing. GPU kernels and near-ties in nearest-neighbour construction can also change a rebuilt feature table or graph slightly.

## MicroLens-100K

Obtain the MicroLens-100K interactions and the official BGE-M3 title, CLIP-RN50 image, and VideoMAE video features from the [MicroLens project](https://github.com/westlake-repl/MicroLens). Put the interactions at `data/raw/microlens100k/pairs.tsv` and the features at `data/raw/microlens100k/features.zip`. Use the ordered-sequence format for `pairs.tsv`: each whitespace-separated row starts with a user ID followed by that user’s item IDs in chronological order.

```bash
python data_prep/microlens.py --raw_dir data/raw/microlens100k \
  --processed_dir data/processed/microlens100k --build_atomic --dataset_root dataset --meta_dir data
```

The MicroLens implementations of HM4SR and ATHWE also use official item tags. Follow the [baseline guide](../baselines/README.md) for the extra metadata and adapter dependencies.
