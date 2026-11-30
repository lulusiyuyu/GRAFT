#!/usr/bin/env bash
# All GRAFT runs of the main table (Table tab:main): 5 datasets x seeds 42-45, one run at a time.
# Run from the repository root. Each run trains with early stopping on validation NDCG@10 and
# prints/logs the full-rank test metrics of the best-validation checkpoint.
#
#   bash scripts/reproduce/run_main.sh
#   DATASETS="beauty toys" SEEDS="42" bash scripts/reproduce/run_main.sh
#   DATA_PATH=/path/to/dataset OUT=runs/main bash scripts/reproduce/run_main.sh
#
# Pick the GPU with CUDA_VISIBLE_DEVICES=<index>; the script passes the same index as gpu_id.
# Afterwards:  python scripts/reproduce/summarize.py runs/main      (per-run table + seed means)
set -euo pipefail

DATASETS=${DATASETS:-"beauty toys games home microlens"}
SEEDS=${SEEDS:-"42 43 44 45"}
DATA_PATH=${DATA_PATH:-dataset}
OUT=${OUT:-runs/main}
PYTHON=${PYTHON:-python}

# RecBole 1.2.0 overwrites CUDA_VISIBLE_DEVICES with its gpu_id (default "0"); keep them equal.
GPU_ARG=${CUDA_VISIBLE_DEVICES:+--gpu_id=$CUDA_VISIBLE_DEVICES}

mkdir -p "$OUT"
for ds in $DATASETS; do
  for seed in $SEEDS; do
    tag="${ds}_s${seed}"
    if grep -q "test result" "$OUT/$tag.log" 2>/dev/null; then
      echo "[skip] $tag (finished log exists)"; continue
    fi
    echo "[run] $tag  $(date '+%F %T')"
    "$PYTHON" run.py --model GRAFT --config_files "configs/$ds.yaml" --seed "$seed" \
      --data_path "$DATA_PATH" --checkpoint_dir="$OUT/ckpt/$tag" ${GPU_ARG:+"$GPU_ARG"} "$@" > "$OUT/$tag.log" 2>&1 || echo "[fail] $tag: run.py exited with $? (see $OUT/$tag.log)"
    grep "test result" "$OUT/$tag.log" | tail -n 1 || true
  done
done
