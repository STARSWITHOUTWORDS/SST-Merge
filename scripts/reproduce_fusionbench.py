"""Reproduce one FusionBench-protocol cell (ACC + BWT) for SST or a baseline.

A single merge trajectory yields both the final-row accuracy and the BWT
diagonal (so evaluation is ``2K-1`` passes, not the full ``K(K+1)/2`` matrix)::

    step s < K-1 : reconstruct the just-arrived task s, evaluate it -> a_s(s)
    step K-1     : reconstruct every task, evaluate each            -> a_t(K)
    BWT = (100/(K-1)) * sum_{t<K-1} [ a_t(K) - a_t(t) ]   (percentage points)

Experts are the FusionBench ``tanganke`` checkpoints, downloaded from the
HuggingFace Hub by default (pass ``--local-cache`` for an offline HF cache).

Example::

    python -m scripts.reproduce_fusionbench --method sst --model ViT-B-32 --K 8 --seed 42

Run the whole grid with ``scripts/run_all.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

THIS = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(THIS)
sys.path.insert(0, PKG)

import torch

from sst import SST, ContinualEMR, ContinualTALL
from sst.clip import load_template, TaskVector
from protocols.fusionbench import FBEvaluator, hf_to_ours, ours_to_hf, load_expert, TASKS

PROTOCOL = "FusionBench (tanganke experts, TALL20 test sets, FusionBench zero-shot heads)"
ORDERINGS = os.path.join(PKG, "configs", "orderings.json")

# SST component-ablation variants (method=sst only) -> SST constructor kwargs.
VARIANTS = {
    "full": dict(),
    "no_residual": dict(use_residual=False),
    "no_align": dict(align=False),
    "direct": dict(reconstruction="direct"),
    "base_only": dict(reconstruction="base_only"),
}


def build_merger(method: str, ptm, device: str, variant: str = "full"):
    if method == "sst":
        return SST(device=device, **VARIANTS[variant])
    if method == "cemr":
        return ContinualEMR()
    if method == "ctall":
        return ContinualTALL(ptm, tall_mask_lambda=0.4)
    raise ValueError(method)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["sst", "cemr", "ctall"], required=True)
    ap.add_argument("--model", default="ViT-B-32", choices=["ViT-B-32", "ViT-B-16", "ViT-L-14"])
    ap.add_argument("--K", type=int, default=8, choices=[8, 14, 20])
    ap.add_argument("--seed", type=int, default=42, help="arrival-order seed (42-51)")
    ap.add_argument("--variant", default="full", choices=list(VARIANTS),
                    help="SST component-ablation variant (method=sst only)")
    ap.add_argument("--num-workers", type=int, default=16,
                    help="DataLoader workers; affects speed only, never the numbers "
                         "(evaluation is deterministic: shuffle=False, drop_last=False).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--local-cache", default=None,
                    help="offline HF hub cache dir; omit to download experts from the Hub.")
    ap.add_argument("--out-dir", default="results/fusionbench")
    a = ap.parse_args()

    if a.variant != "full" and a.method != "sst":
        ap.error("--variant applies to --method sst only (the baselines have no components to ablate)")

    orderings = json.load(open(ORDERINGS))
    datasets = orderings[str(a.K)][str(a.seed)]
    assert len(datasets) == a.K

    out_dir = os.path.join(a.out_dir, a.method, a.model)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"K{a.K}_seed{a.seed}" + ("" if a.variant == "full" else f"_{a.variant}")

    ptm = load_template(a.model)
    merger = build_merger(a.method, ptm, a.device, a.variant)
    ev = FBEvaluator(a.model, device=a.device, num_workers=a.num_workers, local_cache=a.local_cache)

    def eval_task(idx: int, ds: str) -> float:
        recon = merger.get_task_vector(idx)
        full = dict(ptm)
        full.update({k: ptm[k] + recon[k].detach().cpu() for k in recon if k in ptm})
        ev.set_vision(ours_to_hf(full))
        acc = ev.evaluate(ds)
        ev.release(ds)
        return acc

    t0 = time.time()
    merge_seconds = 0.0
    diag = {}
    for s, ds in enumerate(datasets):
        tm = time.time()
        expert = hf_to_ours(load_expert(a.model, TASKS[ds][0], a.local_cache), ptm)
        tv = TaskVector(ptm, expert)
        if a.method == "ctall":
            merger.add_task(tv, ft_check=expert)
        else:
            merger.add_task(tv)
        del tv, expert                          # keep one expert resident at a time
        merge_seconds += time.time() - tm
        if s < len(datasets) - 1:               # diagonal a_s(s)
            diag[ds] = eval_task(s, ds)
            print(f"  diag  {s + 1:2d}/{a.K} {ds:14s} {100 * diag[ds]:6.2f}   {time.time() - t0:.0f}s",
                  flush=True)

    final = {}                                  # final row a_t(K), same trajectory
    for t, ds in enumerate(datasets):
        final[ds] = eval_task(t, ds)
        print(f"  final {t + 1:2d}/{a.K} {ds:14s} {100 * final[ds]:6.2f}   {time.time() - t0:.0f}s",
              flush=True)

    bwt = 100.0 * sum(final[d] - diag[d] for d in diag) / len(diag)
    avg = sum(final.values()) / len(final)

    out = {
        "model": a.model, "K": a.K, "seed": a.seed, "method": a.method,
        "variant": a.variant,
        "protocol": PROTOCOL, "datasets": datasets,
        "fusionbench_tasks": [TASKS[d][0] for d in datasets],
        "diagonal_a_t_t": diag, "final_row_a_t_K": final,
        "avg_final_accuracy": avg, "BWT": bwt,
        "merge_seconds": merge_seconds, "seconds": time.time() - t0,
        "meta": {"torch": torch.__version__, "num_workers": a.num_workers,
                 "tall_mask_lambda": 0.4 if a.method == "ctall" else None},
    }
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"== {a.method} {a.model} {tag}: avg {100 * avg:.4f}  BWT {bwt:+.4f} pp   "
          f"{out['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
