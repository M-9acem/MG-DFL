#!/bin/bash
# Generate the paper grid and submit it as a Slurm array (RUNS_PER_TASK runs share one GPU).
# At most MAX_JOBS array tasks run at once (cluster quota); by default the grid is packed
# into exactly MAX_JOBS tasks.
#   bash slurm/submit_grid.sh                       # default grid, 9 concurrent jobs
#   MAX_JOBS=4 bash slurm/submit_grid.sh --seeds 0 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$HOME/FLF/fl_hypparams_runner_env/bin/python}"
GRID="${GRID:-experiments/paper_grid.jsonl}"
MAX_JOBS="${MAX_JOBS:-9}"
mkdir -p logs/slurm logs/runs experiments
"$PY" scripts/make_grid.py --out "$GRID" "$@"
N=$(grep -c . "$GRID")
RUNS_PER_TASK="${RUNS_PER_TASK:-$(( (N + MAX_JOBS - 1) / MAX_JOBS ))}"
TASKS=$(( (N + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))
GRID="$GRID" RUNS_PER_TASK="$RUNS_PER_TASK" PYTHON="$PY" \
    sbatch --export=ALL --array=0-$((TASKS - 1))%"$MAX_JOBS" slurm/run_grid.sbatch
