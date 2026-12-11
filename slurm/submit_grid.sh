#!/bin/bash
# Generate the paper grid and submit it as a Slurm array (RUNS_PER_TASK runs share one GPU).
#   bash slurm/submit_grid.sh            # default grid
#   RUNS_PER_TASK=2 bash slurm/submit_grid.sh --seeds 0 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$HOME/FLF/fl_hypparams_runner_env/bin/python}"
GRID="${GRID:-experiments/paper_grid.jsonl}"
RUNS_PER_TASK="${RUNS_PER_TASK:-3}"
mkdir -p logs/slurm logs/runs experiments
"$PY" scripts/make_grid.py --out "$GRID" "$@"
N=$(grep -c . "$GRID")
TASKS=$(( (N + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))
GRID="$GRID" RUNS_PER_TASK="$RUNS_PER_TASK" PYTHON="$PY" \
    sbatch --export=ALL --array=0-$((TASKS - 1)) slurm/run_grid.sbatch
