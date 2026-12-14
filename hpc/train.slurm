#!/bin/bash
# One experiment, one seed per array task. From the project root:
#
#   sbatch --array=0-2 hpc/train.slurm crop768 1 2 3       # seeds 1, 2, 3 of experiments/crop768.py
#   sbatch --array=0-2 hpc/train.slurm graffiti_v2 42 1 2
#
# Array index i trains the i-th seed listed. Runs already in runs/ are skipped, so resubmitting after a timeout
# just continues. Before the first job, once on the login node (needs HF_TOKEN for the private dataset):
#   uv sync && uv run python -m graffiti fetch-data && uv run python -m graffiti prepare
# (a job that uses "syn" also generates build/synthetic once; submit one seed first, or run `prepare` + one seed).
#
# Adjust the partition / account / GPU lines to your cluster (`sinfo`, your allocation's docs).
#SBATCH --job-name=graffiti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%A_%a.out
#SBATCH --partition=gpu
#SBATCH --account=seis767
#SBATCH --qos=seis767_gpu

set -euo pipefail
EXP=${1:?usage: sbatch --array=0-N hpc/train.slurm EXPERIMENT SEED [SEED ...]}
shift
SEEDS=("$@")
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p hpc/logs
export PATH="$HOME/.local/bin:$PATH"
# module load cuda   # if your cluster needs it
echo "$(date) | $EXP seed $SEED | $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader)"
source hpc/gpu_env.sh  # GPU check; falls back to a CUDA 12.6 build of PyTorch if the driver is too old
uv run python -m graffiti train "$EXP" --seed "$SEED" --log-every 5
