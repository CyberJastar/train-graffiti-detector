#!/bin/bash
# Retrain every experiment in experiments/ (39 runs: 13 experiments x seeds 124, 128, 171) on ONE GPU with at most
# $PARALLEL runs at a time (one run needs < 24 GB; an H100 NVL has 94 GB), then write all comparisons to
# results/retrain/ (report.md = the release notes). Submitted by hpc/retrain_all.sh. Runs already saved in runs/ are
# skipped, so resubmitting after a timeout continues:   sbatch hpc/retrain_all.slurm
# Also runs outside Slurm (e.g. on a desktop):            bash hpc/retrain_all.slurm
#
# Cluster settings: the single GPU node (4x H100 NVL, 64 CPUs, 770 GB) is in partition gpu; account seis767.
# The default partition (cpu) has no GPUs. Override without editing: export SBATCH_PARTITION / SBATCH_ACCOUNT / SBATCH_QOS.
#SBATCH --job-name=retrain-all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=seis767
#SBATCH --qos=seis767_gpu

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$PATH"
# module load cuda   # if your cluster needs it
export UV_NO_SYNC=1  # `uv run` uses the environment as it is (retrain_all.sh synced it); never re-syncs mid-job
unset VIRTUAL_ENV     # an activated venv from the submitting shell must not redirect installs
# runs at a time: one run peaks at ~12–20 GB, so 2 on a large GPU (H100 NVL: 94 GB), 1 on a 24 GB card (two
# runs at once ran out of memory on an RTX 4090). PARALLEL=N overrides.
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
PARALLEL=${PARALLEL:-$([ "${GPU_MB:-0}" -ge 60000 ] && echo 2 || echo 1)}
OUT=results/retrain
LOGS=$OUT/logs
mkdir -p "$LOGS" hpc/logs

{
  echo "date:      $(date -Is)"
  echo "host:      $(hostname)"
  echo "slurm job: ${SLURM_JOB_ID:-none} (cpus ${SLURM_CPUS_PER_TASK:-?}, mem ${SLURM_MEM_PER_NODE:-?} MB, parallel runs $PARALLEL)"
  echo "git:       $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
  echo "data:      $(cat hpc/logs/data_revision.txt 2>/dev/null || echo unknown) ($(uv run python -c 'from graffiti import paths; print(paths.HF_DATASET)'))"
  echo; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  echo; uv run python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'
  echo; uv pip freeze
} > "$LOGS/environment.txt" 2>&1

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 60 > "$LOGS/gpu_memory.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

source hpc/gpu_env.sh  # GPU check; falls back to a CUDA 12.6 build of PyTorch if the driver is too old
{ echo; echo "== environment actually used: ${UV_PROJECT_ENVIRONMENT:-.venv}"
  uv run python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
  [ -n "${UV_PROJECT_ENVIRONMENT:-}" ] && uv pip freeze --python "$UV_PROJECT_ENVIRONMENT/bin/python"
} >> "$LOGS/environment.txt" 2>&1 || true

echo "== $(date -Is) prepare + tests"
uv run python -m graffiti prepare
uv run pytest -q
# the synthetic frames, once, before runs start in parallel (made from the v1 train labels, like the experiment)
uv run python -c "
from graffiti import data, experiments
for e in experiments.load('synthetic'):
    with data.use_labels(e.labels):
        print('synthetic frames:', len(data.resolve(e.train)) - len(data.stems('train')))"

# one line per run: "<experiment file> <experiment name> <seed>"; Model 1 (~30 min a run) first, so the two slots
# finish together, then Model 2 (~10–15 min) experiment by experiment
PAIRS=$(uv run python -m graffiti list --pairs)  # car_v* sort first
N=$(echo "$PAIRS" | wc -l)
echo "== $(date -Is) training: $N runs, $PARALLEL at a time"
train_one() {  # experiment file, experiment name, seed
  local run="$2_s$3"
  echo "$(date -Is) start $run"
  if uv run python -m graffiti train "$1" --name "$2" --seed "$3" --log-every 5 > "$LOGS/$run.log" 2>&1; then
    echo "$(date -Is) done  $run ($(tail -1 "$LOGS/$run.log"))"
  else
    echo "$(date -Is) FAILED $run: see $LOGS/$run.log"; tail -20 "$LOGS/$run.log"; return 1
  fi
}
export -f train_one
export LOGS
echo "$PAIRS" | xargs -P "$PARALLEL" -L1 bash -c 'train_one "$0" "$1" "$2"'
uv run python -m graffiti list

echo "== $(date -Is) comparisons"
uv run python -m graffiti car-compare car_v1 car_v2 car_v3 --out "$OUT/model1"
uv run python -m graffiti learning-curve --out "$OUT/model2"
for exp in synthetic m21_bush crop768; do
  uv run python -m graffiti compare graffiti_v1 "$exp" --autoracks --out "$OUT/model2"
done
uv run python -m graffiti compare graffiti_v1 graffiti_v2 --labels v2 --autoracks --out "$OUT/model2"
for exp in encoder_r50 encoder_convnext; do  # encoder comparison, against the v2 baseline
  uv run python -m graffiti compare graffiti_v2 "$exp" --autoracks --out "$OUT/model2"
done

{ echo "# Retrain: all experiments, seeds $(uv run python -c 'from graffiti.config import SEEDS; print(", ".join(map(str, SEEDS)))')"
  echo
  echo "Commit $(git rev-parse --short HEAD), data $(cat hpc/logs/data_revision.txt 2>/dev/null || echo local), $(grep -m1 -A1 '== environment actually used' "$LOGS/environment.txt" | tail -1)."
  echo "Every experiment: 3 runs (seeds drawn at random, graffiti/config.py), mean ± sd and Welch t."
  echo
  echo "## Model 2"
  echo
  cat "$OUT/model2/learning_curve.md"; echo
  for f in "$OUT"/model2/compare_*.md; do cat "$f"; echo; done
  echo "## Model 1 across label versions"
  echo
  tail -n +2 "$OUT/model1/report.md" | sed 's/^## /### /'
} > "$OUT/report.md"
echo "== $(date -Is) finished; report: $OUT/report.md"
cp "hpc/logs/${SLURM_JOB_NAME:-retrain-all}-${SLURM_JOB_ID:-local}.out" "$LOGS/" 2>/dev/null || true
