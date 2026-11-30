# LLM-ESR adapter

LLM-ESR (Liu et al., NeurIPS 2024), SASRec backbone, run from the authors' code
`Applied-Machine-Learning-Lab/LLM-ESR @e5dc388` plus `baselines/patches/llm_esr.patch`.
The author release we started from is byte-identical to that commit.

## Reproduce the Table 3 row

From the repository root, after `bash baselines/fetch.sh LLM-ESR` and the data preparation
(`dataset/<ds>/`, `data/processed/<ds>/`):

```bash
for ds in beauty toys games home microlens; do
  python -m baselines.adapters.llm_esr.prepare_data --config configs/baselines/llm_esr_$ds.yaml   # CPU, < 2 min
  for s in 42 43 44; do
    CUDA_VISIBLE_DEVICES=<gpu> python -m baselines.adapters.llm_esr.run_llmesr \
        --config configs/baselines/llm_esr_$ds.yaml --seed $s
  done
done
```

Each run writes `baselines/work/llm_esr/results/llmesr_<ds>_s<seed>_b1024_causal_ce_test_ranks.csv`
and `...json` (key `test`: R/N/M/HR @5/10/20/50). Checkpoints and logs go to
`baselines/work/llm_esr/{saved,log}/` (the upstream layout). `--test_only` re-evaluates a saved
checkpoint and rewrites the per-user ranks.

Expected test metrics (mean ± sample std over seeds 42-44), as in Table 3:

| dataset | R@10 | N@10 | M@10 |
|---|---|---|---|
| Beauty | 0.0741 ± 0.0007 | 0.0379 ± 0.0002 | 0.0270 ± 0.0004 |
| Toys | 0.0763 ± 0.0009 | 0.0384 ± 0.0001 | 0.0269 ± 0.0003 |
| Games | 0.1153 ± 0.0021 | 0.0578 ± 0.0011 | 0.0405 ± 0.0008 |
| Home | 0.0263 ± 0.0005 | 0.0135 ± 0.0003 | 0.0097 ± 0.0003 |
| MicroLens | 0.0877 ± 0.0008 | 0.0464 ± 0.0004 | 0.0338 ± 0.0003 |

Every Table 3 run also writes the uniform summary
`baselines/work/results/llm_esr_<dataset>_s<seed>.json` (`model`, `dataset`, `seed`, `valid`, `test`)
that `baselines/collect_results.py` averages and compares with Table 3 (runs with a --tag, e.g. smoke tests, are
skipped).

## What differs from the release

Patch (`baselines/patches/llm_esr.patch`, 8 files):

1. **Causal masks (`--causal`).** The release comments out the causal `attn_mask` in
   `models/SASRec.py::SASRecBackbone.forward` (the triangular mask is computed but not passed),
   and `models/utils.py::Multi_CrossAttention` masks only padding. With the seq-to-seq loss,
   position t is trained to predict item t+1 while it can attend to the input at t+1, i.e. to its
   own target. The patch passes the mask in the self-attention and adds the upper-triangular future
   mask in the cross-attention. On Beauty (seed 42, batch 128, otherwise the release settings) the
   fix alone raises test N@10 from 0.0179 to 0.0217.
2. **Full-rank evaluation (`--full_rank`).** The release ranks the target among 100 sampled
   negatives. The patch scores all items 1..N (PAD and MASK excluded), rank = number of items with
   a strictly higher score, no history masking (as RecBole). `metric_report` is extended to
   R/N/M@{5,10,20,50}.
3. **Training objective (`--ce_loss`).** Full-catalogue softmax CE at every non-padded position in
   place of BCE with one sampled negative; the self-distillation term is unchanged. We treated the
   objective as a hyperparameter and validation N@10 chose CE on all five datasets (seed 42; BCE /
   CE validation N@10: Beauty 0.0288 / 0.0520, Toys 0.0273 / 0.0508, Games 0.0453 / 0.0657,
   Home 0.0097 / 0.0174, MicroLens 0.0341 / 0.0574).
4. **Memory only, values unchanged.** Similar-user features are computed under `no_grad` (the
   release detaches them right after); full-rank scoring multiplies the last-position feature by all
   item embeddings instead of gathering a (B, N, d) tensor.
5. `--no_anomaly` skips `torch.autograd.set_detect_anomaly(True)` (speed only); `np.Inf` ->
   `np.inf` (numpy 2); new dataset names in `--dataset`.

Data (`prepare_data.py`): the "LLM" item embedding is the shared frozen text channel
(`vlm_emb.npy[:, 0]`, 256-d) that every multimodal baseline reads; the ID view is initialised
with its 64-d PCA; similar users are the 100 nearest users by cosine of the mean item-text vector
of the training history. LLM-ESR's own leave-one-out split equals ours. On MicroLens the text
channel is the official BGE-M3 feature reduced to 256-d. Note that LLM-ESR keeps only the last
`max_len`=50 training positions per user (112 MicroLens users have longer sequences).

Protocol values: batch 1024, max_len 50, d=64, at most 200 epochs, patience 20 on validation
N@10; all other hyperparameters are the release defaults (2 layers, 1 head, dropout 0.5,
lr 1e-3, alpha 0.1, kd similar-user distillation with 10 similar users, cross attention,
frozen LLM embedding).

Verified: the patch applied to a fresh clone gives the 8 files byte-identical to the copy that
produced the paper's runs, and `prepare_data.py` reproduces the four input files of Beauty and
MicroLens byte for byte.
