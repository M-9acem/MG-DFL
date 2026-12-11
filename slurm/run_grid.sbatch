#!/bin/bash -l
# Slurm array: each task runs RUNS_PER_TASK grid entries concurrently on one GPU.
# Entries are interleaved (task i runs i, i+T, i+2T, ... with T array tasks) so that
# long K=1 baselines and short runs are spread evenly over the GPUs.
#   GRID=experiments/paper_grid.jsonl RUNS_PER_TASK=6 \
#   sbatch --array=0-8%9 slurm/run_grid.sbatch
#SBATCH --job-name=mgdfl
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

GRID="${GRID:-experiments/paper_grid.jsonl}"
RUNS_PER_TASK="${RUNS_PER_TASK:-3}"
PY="${PYTHON:-$HOME/FLF/fl_hypparams_runner_env/bin/python}"
DATA_DIR="${DATA_DIR:-data}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
N=$(grep -c . "$GRID")
NTASKS="${SLURM_ARRAY_TASK_COUNT:-$(( (N + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))}"

echo "host=$(hostname) task=$TASK grid=$GRID python=$PY"
nvidia-smi -L || true

pids=()
for ((k = 0; k < RUNS_PER_TASK; k++)); do
    i=$((TASK + k * NTASKS))
    [ "$i" -ge "$N" ] && break
    "$PY" -u scripts/train.py --grid "$GRID" --index "$i" --data_dir "$DATA_DIR" \
        > "logs/runs/${SLURM_ARRAY_JOB_ID:-local}_${i}.log" 2>&1 &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done status=$status at $(date)"
exit $status
