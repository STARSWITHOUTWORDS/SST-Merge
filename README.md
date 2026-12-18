<div align="center">

# Oblivion-Resistant Continual Model Merging via Streaming Subspace Tracking

[![Conference](https://img.shields.io/badge/AAAI-2027-1f6feb.svg)](https://aaai.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.25108-b31b1b.svg)](https://arxiv.org/abs/2612.25108)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[Yuxin Wu](https://github.com/starswithoutwords), [Hongteng Xu](https://hongtengxu.github.io/)**
Gaoling School of Artificial Intelligence, Renmin University of China

Official implementation of our **AAAI-2027** paper.

</div>

> **SST** merges a *stream* of fine-tuned experts into a single model, one at a time, **without
> keeping any past checkpoint and without any training or test-time optimization**, and can then
> reconstruct a specialized model for any seen task on demand. It resists *task oblivion* — the
> degradation of earlier tasks as new ones arrive — by continually re-aligning the compact state it
> keeps for every task into the current shared subspace.

<div align="center"><img src="assets/intro.png" width="85%" alt="SST vs. competitors on the 8-task continual benchmark"></div>

## Highlights

- **Data-free & training-free.** Each expert is absorbed in one pass using closed-form linear algebra; no task data, no gradients, no test-time tuning.
- **Oblivion-resistant.** State-matrix alignment keeps earlier tasks reconstructable as the stream grows; SST attains the best final accuracy in **every** evaluated setting and a **positive mean backward transfer**.
- **Compact storage.** Storage grows linearly in the number of tasks with a small per-task increment (compact `r x r` state matrices), not by stockpiling checkpoints.
- **Order-robust.** Accuracy varies little across arrival orders.

## Method

For each tracked weight matrix SST maintains a small set of statistics, updated online as experts arrive:

| statistic | meaning |
|---|---|
| `S` | cumulative task vector (exact sum of arrived task vectors) |
| `U, V` | rank-`r` principal subspaces of `S` (truncated SVD) |
| `W_t` | a compact `r x r` state matrix per task, `W_t = Uᵀ Δ_t V` |

MLP layers additionally keep a small low-rank residual factor per task (the `R̃_t` term below).

When expert `T+1` arrives, `S` and its subspaces are recomputed and **all earlier state matrices are aligned** into the new basis via the change-of-basis matrices `L = U_newᵀ U_old`, `R = V_newᵀ V_old`:

```
W_t  <-  L W_t Rᵀ         (state-matrix alignment — the core of oblivion resistance)
```

At inference the task-`t` vector is reconstructed data-free in closed form:

```
Δ_t  =  (tr(Σ)/min(m,n)) · U Vᵀ          isotropic spectral calibration
        + β_c · ( U W_t Vᵀ − (1/T) S )   centered task-specific component
        + β_c · R̃_t                       MLP low-rank residual refinement
```

where `β_c` is a per-layer coefficient shared by all tasks, obtained as the closed-form least-squares
solution clipped to `[β_0, β_max]`.

<div align="center"><img src="assets/framework.png" width="90%" alt="SST framework overview"></div>

## Main results (FusionBench protocol)

Final average accuracy (%) and backward transfer (BWT, pp), mean over 10 arrival orders (seeds 42–51),
on CLIP ViT backbones with task streams of length `K ∈ {8, 14, 20}`. These three rows are the methods
run with this repository; the full comparison against prior work is in the paper.

| ACC (%) | B/32 · K=8/14/20 | B/16 · K=8/14/20 | L/14 · K=8/14/20 |
|---|---|---|---|
| **SST (ours)** | **88.93 / 85.24 / 82.75** | **91.28 / 88.41 / 86.66** | **93.87 / 92.30 / 91.61** |
| C.EMR | 72.25 / 59.70 / 53.61 | 81.46 / 67.52 / 60.70 | 82.41 / 69.61 / 56.56 |
| C.TALL | 63.73 / 59.77 / 60.66 | 74.15 / 64.95 / 62.54 | 66.28 / 62.72 / 62.41 |

| BWT (pp) | B/32 · K=8/14/20 | B/16 · K=8/14/20 | L/14 · K=8/14/20 |
|---|---|---|---|
| **SST (ours)** | **+2.84 / −0.91 / −3.74** | **+2.36 / −0.55 / −2.52** | **+4.86 / +0.75 / −0.59** |
| C.EMR | −12.01 / −12.24 / −15.50 | −6.78 / −10.66 / −14.96 | −7.67 / −12.69 / −20.18 |
| C.TALL | −28.87 / −30.02 / −28.84 | −19.68 / −27.25 / −29.39 | −31.24 / −32.46 / −32.25 |

SST's 9-cell mean accuracy is **89.01%** (best in every cell) with a 9-cell mean BWT of **+0.28 pp**.

## Installation

```bash
git clone https://github.com/starswithoutwords/sst-merge
cd sst-merge
pip install -r requirements.txt
```

CLIP backbones download automatically via `open_clip` (OpenAI weights); FusionBench experts and test
sets download automatically from the HuggingFace Hub (`tanganke/*`) on first use.

## Quick start

Reproduce a single cell (SST on ViT-B/32, stream length 8, order seed 42):

```bash
python -m scripts.reproduce_fusionbench --method sst --model ViT-B-32 --K 8 --seed 42
```

This runs one merge trajectory and reports the final average accuracy and BWT, writing
`results/fusionbench/sst/ViT-B-32/K8_seed42.json`. Methods: `sst`, `cemr` (C.EMR), `ctall` (C.TALL).

No GPU and no data are needed to check the implementation itself:

```bash
pytest -q
```

## Reproducing the main tables

```bash
# full grid: 3 methods x 3 backbones x K{8,14,20} x seeds 42-51  (safe to re-run; finished cells skip)
bash scripts/run_all.sh

# aggregate your runs into the mean +/- std tables above (sample std, ddof=1; equal-weight 9-cell mean)
python -m scripts.aggregate
```

Subset with environment variables, e.g. `METHODS="sst" MODELS="ViT-B-32" KS="8" bash scripts/run_all.sh`.
For an offline HuggingFace cache, pass `LOCAL_CACHE=/path/to/hf_hub_cache`.

## Component ablations

`--variant` evaluates individual SST components (method `sst` only), using the same FusionBench experts
as the main experiments:

```bash
python -m scripts.reproduce_fusionbench --method sst --model ViT-B-32 --K 8 --seed 42 --variant no_align
```

| variant | effect |
|---|---|
| `full` | the full method (default) |
| `no_align` | w/o state-matrix alignment (earlier states left stale) |
| `no_residual` | w/o MLP residual refinement |
| `direct` | reconstruct `U W_t Vᵀ` only (no base / β / centering) |
| `base_only` | isotropic base shared by all tasks (no per-task term) |

The ablation table in the paper (Table 3) is reported on the ISO/TSV checkpoints, not the FusionBench
experts, so these numbers illustrate the same components under the main protocol rather than reproducing
that table exactly.

## Repository layout

```
sst/
  mergers/            SST and the two reconstruction baselines (C.EMR, C.TALL)
  clip.py             open_clip pre-trained template + task-vector delta
protocols/fusionbench/
  convert.py          exact HF <-> open_clip expert conversion (q/k/v <-> in_proj)
  evaluator.py        TALL20 test sets, FusionBench zero-shot heads
scripts/
  reproduce_fusionbench.py   run one cell (ACC + BWT in one pass)
  run_all.sh / aggregate.py  run the grid / build the tables
  make_orderings.py          regenerate / verify orderings.json from base_ids
configs/
  orderings.json      the 30 exact arrival orders (K x seed)
  base_ids.json       the 20 canonical dataset IDs (nested pools)
  hyperparams.json    SST and baseline hyperparameters
tests/                self-contained functional tests
```

## Datasets, backbones, and protocol

- **Backbones:** CLIP ViT-B/32, ViT-B/16, ViT-L/14 (OpenAI initialization, open_clip layout).
- **Task pools are nested:** `K=8` is the standard Task-Arithmetic benchmark; `K=14` and `K=20` extend it
  (first 14 / 20 of the 20 IDs in `configs/base_ids.json`). The exact arrival order per `(K, seed)` is
  fixed in `configs/orderings.json`.
- **Protocol:** FusionBench `tanganke` experts, TALL20 test sets, FusionBench zero-shot heads;
  deterministic evaluation (batch 128, no shuffle), so `--num-workers` affects speed only, never the
  numbers. SST operates on the open_clip layout (attention q/k/v concatenated into `in_proj`), so
  experts are converted before merging.
- **EMNIST note:** the FusionBench protocol uses the EMNIST *Letters* split.

## Citation

```bibtex
@inproceedings{wu2027sst,
  title     = {Oblivion-Resistant Continual Model Merging via Streaming Subspace Tracking},
  author    = {Wu, Yuxin and Xu, Hongteng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

Evaluation uses [FusionBench](https://github.com/tanganke/fusion_bench) and the `tanganke` CLIP experts.
This work was supported by the MoE Fundamental/Interdisciplinary Breakthrough Plan (No. JYB2025XDXM702),
the Beijing Major Science and Technology Project (No. Z251100008425002), and the fund for building
world-class universities (disciplines) at Renmin University of China.

## License

Released under the [MIT License](LICENSE).
