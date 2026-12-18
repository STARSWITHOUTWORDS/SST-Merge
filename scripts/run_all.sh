#!/usr/bin/env bash
# Reproduce the FusionBench main grid: {sst, cemr, ctall} x {ViT-B-32, ViT-B-16,
# ViT-L-14} x K{8,14,20} x seed{42..51}. Already-finished cells are skipped, so
# the script is safe to re-run after an interruption.
#
# Usage:
#   bash scripts/run_all.sh                       # full grid (270 runs)
#   METHODS="sst" MODELS="ViT-B-32" KS="8" SEEDS="42" bash scripts/run_all.sh
#   LOCAL_CACHE=/path/to/hf_hub_cache bash scripts/run_all.sh   # offline experts
set -euo pipefail

cd "$(dirname "$0")/.."

METHODS="${METHODS:-sst cemr ctall}"
MODELS="${MODELS:-ViT-B-32 ViT-B-16 ViT-L-14}"
KS="${KS:-8 14 20}"
SEEDS="${SEEDS:-42 43 44 45 46 47 48 49 50 51}"
OUT_DIR="${OUT_DIR:-results/fusionbench}"
EXTRA=()
[ -n "${LOCAL_CACHE:-}" ] && EXTRA+=(--local-cache "$LOCAL_CACHE")

for method in $METHODS; do
  for model in $MODELS; do
    for K in $KS; do
      for seed in $SEEDS; do
        out="$OUT_DIR/$method/$model/K${K}_seed${seed}.json"
        if [ -f "$out" ]; then
          echo "[skip] $out"
          continue
        fi
        echo "[run ] $method $model K=$K seed=$seed"
        python -m scripts.reproduce_fusionbench \
          --method "$method" --model "$model" --K "$K" --seed "$seed" \
          --out-dir "$OUT_DIR" "${EXTRA[@]}"
      done
    done
  done
done

echo "Done. Aggregate with: python -m scripts.aggregate --results-dir $OUT_DIR"
