#!/usr/bin/env python
"""Write the experiment grid of the paper (Section IV) to a JSONL file.

Groups
  baseline  : single-step gossip (K=1, beta=0) with the four mixing rules of
              Section II plus the optimally tuned equal-weight rule I - alpha* L.
  mgdfl     : MG-DFL = K-step gossip + memory beta* on Jaccard mixing, K in {3,4,5,8}.
  mgdfl_carry: MG-DFL with the memory carried across rounds, K in {1,5} (ablation).
  nomem     : memory-free multi-step gossip (beta=0), K in {3,4,5,8}  (ablation).
  mgdfl_lap : MG-DFL on M = I - alpha* L with the closed-form (alpha*, beta*), K=5 (reset)
              and K in {1,5} with the memory carried across rounds.

Each configuration is run for every learning rate in --lrs (the paper tunes the
learning rate per scheme and reports the best) and every seed in --seeds.
"""

import argparse
import json


def grid(lrs, seeds, rounds_k1, rounds_multi, out_dir):
    cfgs = []

    def add(group, mixing, K, memory, memory_init="reset", only_lrs=None):
        for lr in only_lrs or lrs:
            for s in seeds:
                name = f"{group}_{mixing}_K{K}_lr{lr:g}_s{s}"
                cfgs.append(dict(name=name, out_dir=out_dir, mixing=mixing, K=K, memory=memory,
                                 memory_init=memory_init, lr=lr, seed=s,
                                 rounds=rounds_k1 if K == 1 else rounds_multi))

    for m in ["metropolis_hastings", "max_degree", "jaccard", "matcha", "laplacian"]:
        add("baseline", m, 1, False)
    for K in [3, 4, 5, 8]:
        add("mgdfl", "jaccard", K, True)
    for K in [1, 5]:  # memory carried across rounds (with reset, K=1 MG-DFL == baseline)
        add("mgdfl_carry", "jaccard", K, True, "carry")
    for K in [3, 4, 5, 8]:
        add("nomem", "jaccard", K, False)
    # Closed-form (alpha*, beta*) on M = I - alpha* L. With the memory reset every round the
    # exact K-step contraction is > 1 on the paper topology (see scripts/spectral_table.py),
    # so a single learning rate suffices to check this empirically.
    add("mgdfl_lap", "laplacian", 5, True, only_lrs=[lrs[-1]])
    for K in [1, 5]:
        add("mgdfl_lap_carry", "laplacian", K, True, "carry")
    return cfgs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="experiments/paper_grid.jsonl")
    p.add_argument("--results", default="results/paper")
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--rounds_k1", type=int, default=1500)
    p.add_argument("--rounds_multi", type=int, default=600)
    a = p.parse_args()
    cfgs = grid(a.lrs, a.seeds, a.rounds_k1, a.rounds_multi, a.results)
    with open(a.out, "w") as f:
        for c in cfgs:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(cfgs)} configs to {a.out}")
