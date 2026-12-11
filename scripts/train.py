#!/usr/bin/env python
"""Run one MG-DFL / baseline experiment.

Examples
--------
# MG-DFL, K=5 gossip steps with optimal memory beta*, Jaccard mixing
python scripts/train.py --name mgdfl_k5 --mixing jaccard --K 5 --memory --lr 0.01 --rounds 600

# Single-step Metropolis-Hastings baseline
python scripts/train.py --name mh_k1 --mixing metropolis_hastings --K 1 --lr 0.001 --rounds 1500

# Run entry i of a grid file (used by the Slurm array)
python scripts/train.py --grid experiments/paper_grid.jsonl --index 3
"""

import argparse
import json
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mgdfl.runner import Config, run  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", help="JSONL file, one config per line")
    p.add_argument("--index", type=int, nargs="*", help="grid line(s) to run")
    for f in fields(Config):
        if f.type in ("bool", bool):
            p.add_argument(f"--{f.name}", action="store_true", default=None)
        elif f.name == "beta":
            p.add_argument("--beta", type=float, default=None)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), str)
            p.add_argument(f"--{f.name}", type=typ, default=None)
    a = p.parse_args()
    overrides = {f.name: getattr(a, f.name) for f in fields(Config) if getattr(a, f.name) is not None}

    if a.grid:
        with open(a.grid) as fh:
            grid = [json.loads(line) for line in fh if line.strip()]
        for i in a.index if a.index is not None else range(len(grid)):
            run(Config(**{**grid[i], **overrides}))
    else:
        run(Config(**overrides))


if __name__ == "__main__":
    main()
