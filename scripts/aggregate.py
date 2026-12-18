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


def _cell(results_dir, method, model, K):
    accs, bwts = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, method, model, f"K{K}_seed*.json"))):
        d = json.load(open(path))
        accs.append(100.0 * d["avg_final_accuracy"])
        bwts.append(d["BWT"])
    return accs, bwts


def _fmt(vals):
    if not vals:
        return "       ---  "
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:6.2f}+/-{s:4.2f}"


def _table(results_dir, method, metric):
    print(f"\n{METHOD_LABELS.get(method, method)} -- {metric}")
    header = "backbone   " + "  ".join(f"K={K:<10}" for K in KS)
    print(header)
    all_means = []
    for model in MODELS:
        row = [f"{model:10s}"]
        for K in KS:
            accs, bwts = _cell(results_dir, method, model, K)
            vals = accs if metric == "ACC (%)" else bwts
            row.append(_fmt(vals))
            if vals:
                all_means.append(statistics.mean(vals))
        print("  ".join(row))
    if all_means:
        print(f"{'9-cell mean':10s}  {statistics.mean(all_means):6.2f}  (n_cells={len(all_means)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/fusionbench")
    a = ap.parse_args()
    for method in ["sst", "cemr", "ctall"]:
        for metric in ["ACC (%)", "BWT (pp)"]:
            _table(a.results_dir, method, metric)


if __name__ == "__main__":
    main()
