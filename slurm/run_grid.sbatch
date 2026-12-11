#!/bin/bash -l
# Slurm array: each task runs RUNS_PER_TASK grid entries concurrently on one GPU.
#   GRID=experiments/paper_grid.jsonl RUNS_PER_TASK=3 \
#   sbatch --array=0-16 slurm/run_grid.sbatch
#SBATCH --job-name=mgdfl
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

GRID="${GRID:-experiments/paper_grid.jsonl}"
RUNS_PER_TASK="${RUNS_PER_TASK:-3}"
PY="${PYTHON:-$HOME/FLF/fl_hypparams_runner_env/bin/python}"
DATA_DIR="${DATA_DIR:-data}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
N=$(grep -c . "$GRID")

echo "host=$(hostname) task=$TASK grid=$GRID python=$PY"
nvidia-smi -L || true

pids=()
for ((k = 0; k < RUNS_PER_TASK; k++)); do
    i=$((TASK * RUNS_PER_TASK + k))
    [ "$i" -ge "$N" ] && break
    "$PY" -u scripts/train.py --grid "$GRID" --index "$i" --data_dir "$DATA_DIR" \
        > "logs/runs/${SLURM_ARRAY_JOB_ID:-local}_${i}.log" 2>&1 &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done status=$status at $(date)"
exit $status
