"""Generate the arrival orderings from the canonical dataset IDs.

For each stream length ``K`` and seed, the arrival order is
``random.Random(seed).shuffle`` applied to the first ``K`` dataset IDs. This
script regenerates ``configs/orderings.json`` and, with ``--check``, verifies the
committed file matches.

    python -m scripts.make_orderings --check
"""

from __future__ import annotations

import argparse
import json
import os
import random

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_IDS = os.path.join(PKG, "configs", "base_ids.json")
ORDERINGS = os.path.join(PKG, "configs", "orderings.json")
KS = [8, 14, 20]
SEEDS = range(42, 52)


def generate():
    base = json.load(open(BASE_IDS))["all_datasets"]
    out = {}
    for K in KS:
        out[str(K)] = {}
        for seed in SEEDS:
            pool = base[:K][:]
            random.Random(seed).shuffle(pool)
            out[str(K)][str(seed)] = pool
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the committed file instead of writing it")
    a = ap.parse_args()
    generated = generate()
    if a.check:
        committed = json.load(open(ORDERINGS))
        assert committed == generated, "orderings.json does not match base_ids.json + documented shuffle"
        print(f"orderings.json matches base_ids.json ({sum(len(v) for v in generated.values())} orderings)")
    else:
        json.dump(generated, open(ORDERINGS, "w"), indent=2)
        print(f"wrote {ORDERINGS}")


if __name__ == "__main__":
    main()
