#!/bin/bash
# GitHub release of the retrain (hpc/retrain_all.sh) or of a sweep (hpc/sweep.sh, which passes OUT, RUNS, TAG, TITLE,
# PREFIX in the environment); submitted to start after the training job succeeds.
# Needs internet on the compute node; if your cluster has none, run  bash hpc/release.sh <train job id>  on the login node.
# Runs on the GPU node (the only node your QoS seis767_gpu is known to cover) but asks for no GPU, just 2 CPUs.
#SBATCH --job-name=retrain-release
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00  # ~3 GB of weights to upload
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --qos=seis767_gpu
#SBATCH --account=seis767
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
bash hpc/release.sh "${TRAIN_JOB:-}"
