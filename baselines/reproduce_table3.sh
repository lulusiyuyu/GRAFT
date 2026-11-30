#!/usr/bin/env bash
# Reproduce one baseline row of Table 3: preparation, every dataset, every seed of the paper,
# then the comparison with the published means.
#
# Usage (from the repository root):
#   bash baselines/reproduce_table3.sh <Model> [dataset ...]
#   bash baselines/reproduce_table3.sh --list
# Models: GRU4Rec NARM SASRec BERT4Rec LightSANs MQSA-TED UniSRec TedRec LLM-ESR SGP4SR
#         HM4SR MCD4SR DMMD4SR ATHWE TMMSRec WEARec
# Datasets: beauty toys games home microlens (default: all five)
#
# Prerequisites: data_prep outputs in dataset/ and data/processed/ (top-level README) and
# `bash baselines/fetch.sh`. HM4SR additionally rebuilds its own interaction files from the raw
# reviews: set RAW_AMAZON (default data/raw/amazon2014, files reviews_<Category>_5.json.gz) and
# MICROLENS_ITEM_FEATURE (default data/raw/microlens1m/item_feature.parquet).
# Choose the GPU with CUDA_VISIBLE_DEVICES. Set DRY_RUN=1 to print the commands only.
set -euo pipefail

MODEL="${1:-}"
[ -z "$MODEL" ] && { sed -n '2,17p' "$0"; exit 1; }
if [ "$MODEL" = "--list" ]; then
  echo "GRU4Rec NARM SASRec BERT4Rec LightSANs MQSA-TED UniSRec TedRec LLM-ESR SGP4SR HM4SR MCD4SR DMMD4SR ATHWE TMMSRec WEARec"
  exit 0
fi
shift
DATASETS=("$@")
[ "${#DATASETS[@]}" -eq 0 ] && DATASETS=(beauty toys games home microlens)
PY="${PYTHON:-python}"
RAW_AMAZON="${RAW_AMAZON:-data/raw/amazon2014}"
MICROLENS_ITEM_FEATURE="${MICROLENS_ITEM_FEATURE:-data/raw/microlens1m/item_feature.parquet}"

run() { echo "+ $*"; [ "${DRY_RUN:-0}" = 1 ] || "$@"; }

recbole_name() { case "$1" in beauty) echo beauty;; toys) echo toys2014;; games) echo games2014;;
                   home) echo home2014;; microlens) echo microlens100k;; *) echo "bad dataset $1" >&2; exit 1;; esac; }
amazon_category() { case "$1" in beauty) echo Beauty;; toys) echo Toys_and_Games;; games) echo Video_Games;;
                      home) echo Home_and_Kitchen;; esac; }

# seeds of Table 3 (Appendix, table of seeds)
seeds() {
  case "$MODEL" in
    WEARec) echo 42 43 44 45 ;;
    SGP4SR|HM4SR|MCD4SR|DMMD4SR|ATHWE|TMMSRec|LLM-ESR) echo 42 43 44 ;;
    *) if [ "$1" = microlens ]; then echo 42 43 44; else echo 42; fi ;;
  esac
}

case "$MODEL" in
  GRU4Rec|NARM|SASRec|BERT4Rec|LightSANs|MQSA-TED|UniSRec|TedRec|SGP4SR|DMMD4SR|WEARec)
    key="$(echo "$MODEL" | tr 'A-Z-' 'a-z_')"
    case "$MODEL" in
      TedRec|SGP4SR|DMMD4SR|WEARec) run bash baselines/fetch.sh "$MODEL" ;;
    esac
    rb=(); for ds in "${DATASETS[@]}"; do rb+=("$(recbole_name "$ds")"); done
    case "$MODEL" in
      UniSRec|TedRec) run "$PY" -m baselines.adapters.unisrec.make_plm_feat --datasets "${rb[@]}" ;;
      DMMD4SR) run "$PY" -m baselines.adapters.dmmd4sr.prepare_features "${rb[@]}" ;;
    esac
    for ds in "${DATASETS[@]}"; do for s in $(seeds "$ds"); do
      run "$PY" -m baselines.run_recbole --config "configs/baselines/${key}_${ds}.yaml" --seed "$s"
    done; done ;;
  LLM-ESR)
    run bash baselines/fetch.sh LLM-ESR
    for ds in "${DATASETS[@]}"; do
      run "$PY" -m baselines.adapters.llm_esr.prepare_data --config "configs/baselines/llm_esr_${ds}.yaml"
      for s in $(seeds "$ds"); do
        run "$PY" -m baselines.adapters.llm_esr.run_llmesr --config "configs/baselines/llm_esr_${ds}.yaml" --seed "$s"
      done
    done ;;
  MCD4SR)
    run bash baselines/fetch.sh MCD4SR
    for ds in "${DATASETS[@]}"; do
      run "$PY" -m baselines.adapters.mcd4sr.prepare_features --config "configs/baselines/mcd4sr_${ds}.yaml"
      for s in $(seeds "$ds"); do
        run "$PY" -m baselines.adapters.mcd4sr.train --config "configs/baselines/mcd4sr_${ds}.yaml" --seed "$s"
      done
    done ;;
  TMMSRec|ATHWE)
    run bash baselines/fetch.sh "$MODEL"
    run "$PY" -m baselines.adapters.time_atomic.build --datasets "${DATASETS[@]}"
    if [ "$MODEL" = TMMSRec ]; then mod=baselines.adapters.tmmsrec.run_tmmsrec; key=tmmsrec;
    else mod=baselines.adapters.athwe.run_athwe; key=athwe; fi
    for ds in "${DATASETS[@]}"; do for s in $(seeds "$ds"); do
      run "$PY" -m "$mod" --config "configs/baselines/${key}_${ds}.yaml" --seed "$s"
    done; done ;;
  HM4SR)
    run bash baselines/fetch.sh HM4SR
    for ds in "${DATASETS[@]}"; do
      if [ "$ds" = microlens ]; then
        run "$PY" -m baselines.adapters.hm4sr.prepare --dataset microlens --item_feature "$MICROLENS_ITEM_FEATURE"
      else
        run "$PY" -m baselines.adapters.hm4sr.prepare --dataset "$ds" \
            --reviews "$RAW_AMAZON/reviews_$(amazon_category "$ds")_5.json.gz"
      fi
      for s in $(seeds "$ds"); do
        run "$PY" -m baselines.adapters.hm4sr.train --dataset "$ds" --seed "$s"
      done
    done ;;
  *) echo "unknown model $MODEL (see --list)" >&2; exit 1 ;;
esac

run "$PY" -m baselines.collect_results --model "$MODEL"
