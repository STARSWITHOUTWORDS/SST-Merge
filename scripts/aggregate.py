"""Aggregate FusionBench run files into the paper's main tables.

Scans the per-cell JSON files written by ``reproduce_fusionbench.py`` and reports,
for each method, the final-average-accuracy table and the BWT table as
``mean +/- std`` over seeds (sample std, ddof=1), plus the equal-weight 9-cell
mean. This operates only on runs you produced yourself; nothing is read from the
paper.

    python -m scripts.aggregate [--results-dir results/fusionbench]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

MODELS = ["ViT-B-32", "ViT-B-16", "ViT-L-14"]
KS = [8, 14, 20]
METHOD_LABELS = {"sst": "SST", "cemr": "C.EMR", "ctall": "C.TALL"}


def _cell(results_dir, method, model, K, variant):
    """Accuracies and BWTs for one (method, model, K, variant) cell.

    Runs are matched on the fields recorded inside each JSON, not on file names,
    and selected by ``variant`` (default ``full``) so ablation runs never leak
    into the main table. One run per seed is kept.
    """
    by_seed = {}
    for path in sorted(glob.glob(os.path.join(results_dir, method, model, "K*_seed*.json"))):
        d = json.load(open(path))
        if (d["method"], d["model"], d["K"], d.get("variant", "full")) != (method, model, K, variant):
            continue
        by_seed[d["seed"]] = (100.0 * d["avg_final_accuracy"], d["BWT"])
    accs = [a for a, _ in by_seed.values()]
    bwts = [b for _, b in by_seed.values()]
    return accs, bwts


def _fmt(vals):
    if not vals:
        return "        ---   "
    m = statistics.mean(vals)
    if len(vals) < 2:
        return f"{m:6.2f} (n=1)   "
    s = statistics.stdev(vals)
    return f"{m:6.2f}+/-{s:4.2f} (n={len(vals)})"


def _table(results_dir, method, metric, variant):
    title = METHOD_LABELS.get(method, method) + (f" [{variant}]" if variant != "full" else "")
    print(f"\n{title} -- {metric}")
    print("backbone   " + "  ".join(f"K={K:<12}" for K in KS))
    cell_means = []
    for model in MODELS:
        row = [f"{model:10s}"]
        for K in KS:
            accs, bwts = _cell(results_dir, method, model, K, variant)
            vals = accs if metric == "ACC (%)" else bwts
            row.append(_fmt(vals))
            if vals:
                cell_means.append(statistics.mean(vals))
        print("  ".join(row))
    if len(cell_means) == len(MODELS) * len(KS):
        print(f"{'9-cell mean':10s}  {statistics.mean(cell_means):6.2f}")
    elif cell_means:
        print(f"{'mean':10s}  {statistics.mean(cell_means):6.2f}  (partial: {len(cell_means)}/9 cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/fusionbench")
    ap.add_argument("--variant", default="full",
                    help="SST ablation variant for the SST table (default: full)")
    a = ap.parse_args()
    for method in ["sst", "cemr", "ctall"]:
        variant = a.variant if method == "sst" else "full"
        for metric in ["ACC (%)", "BWT (pp)"]:
            _table(a.results_dir, method, metric, variant)


if __name__ == "__main__":
    main()
