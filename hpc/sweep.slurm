#!/bin/bash
# One tuning sweep: train a baseline experiment and the candidates on ONE GPU,
# $PARALLEL runs at a time, then compare each candidate with the baseline into results/sweep/<NAME>/report.md.
#
# Usually submitted by hpc/sweep.sh on the login node, which also updates the clone and queues the GitHub release:
#   bash hpc/sweep.sh schedule sweep/base5 sweep/sched40 sweep/sched60 sweep/sched100           # LR schedule
# Directly (no release):
#   sbatch hpc/sweep.slurm NAME BASE NEW [NEW ...]
#
# Across several GPUs (hpc/sweep.sh with SHARDS=n): submitted as a job array, one GPU per task. Task i trains every n-th
# run that isn't saved yet (runs[i::n]) and stops; it doesn't compare. sweep.sh then queues this script once more as a
# plain job (afterok on the whole array): every run is saved by then, so it only scores, compares and writes the report.
#
# BASE and NEW are experiment files (experiments/<file>.py), each with its 5 seeds (config.SWEEP_SEEDS). Runs already
# saved in runs/ are skipped, so resubmitting after a timeout continues. Also runs without Slurm: bash hpc/sweep.slurm ...
#
# Before submitting, in the cluster clone (the one hpc/retrain_all.sh made, which already has the data):
#   git pull --ff-only && uv sync
# Afterwards, copy the runs and the report to your machine (from your machine; weights are ~100 MB a run):
#   rsync -av CLUSTER:train-graffiti-detector/runs/graf_r34_v2* runs-hpc/
#   rsync -av CLUSTER:train-graffiti-detector/results/sweep/ results/sweep/
# Into runs-hpc/, NOT runs/: the same seed trains differently on the H100 than on the 4090, and the cluster's
# graf_r34_v2_s{124,128,171} would overwrite the local ones of the same name. Read them with GRAFFITI_RUNS=runs-hpc.
#
# Cluster settings as in retrain_all.slurm (partition gpu, account seis767; override with SBATCH_PARTITION etc.).
#SBATCH --job-name=sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --partition=gpu
#SBATCH --account=seis767
#SBATCH --qos=seis767_gpu

set -euo pipefail
NAME=${1:?usage: sbatch hpc/sweep.slurm NAME BASE NEW [NEW ...]}
BASE=${2:?usage: sbatch hpc/sweep.slurm NAME BASE NEW [NEW ...]}
shift 2
NEWS=("$@")
[ ${#NEWS[@]} -gt 0 ] || { echo "usage: sbatch hpc/sweep.slurm NAME BASE NEW [NEW ...]"; exit 1; }

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PATH="$HOME/.local/bin:$PATH"
# module load cuda   # if your cluster needs it
export UV_NO_SYNC=1  # `uv run` uses the environment as it is (synced before submitting); never re-syncs mid-job
unset VIRTUAL_ENV     # an activated venv from the submitting shell must not redirect installs
# runs at a time: 2 on a large GPU (H100 NVL: 94 GB), 1 on a 24 GB card. PARALLEL=N overrides.
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
PARALLEL=${PARALLEL:-$([ "${GPU_MB:-0}" -ge 60000 ] && echo 2 || echo 1)}
OUT=results/sweep/$NAME
LOGS=$OUT/logs
mkdir -p "$LOGS" hpc/logs
SHARD=${SLURM_ARRAY_TASK_ID:-}  # set only in an array task (SHARDS > 1)
SHARD_COUNT=${SLURM_ARRAY_TASK_COUNT:-1}
SUFFIX=${SHARD:+-shard$SHARD}    # per-task file names, so the tasks don't overwrite each other's environment / GPU log

source hpc/gpu_env.sh  # GPU check; falls back to a CUDA 12.6 build of PyTorch if the driver is too old
{
  echo "date:      $(date -Is)"
  echo "host:      $(hostname)"
  echo "slurm job: ${SLURM_JOB_ID:-none}${SHARD:+ (array task $SHARD of $SHARD_COUNT)} (parallel runs $PARALLEL)"
  echo "git:       $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted change(s)"
  echo "sweep:     $BASE vs ${NEWS[*]}"
  echo; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  echo "environment: ${UV_PROJECT_ENVIRONMENT:-.venv}"
  uv run python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
} > "$LOGS/environment$SUFFIX.txt" 2>&1

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 60 > "$LOGS/gpu_memory$SUFFIX.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

echo "== $(date -Is) prepare + tests"
# one task at a time: array tasks start together, and prepare rewrites build/supplemental/frames.csv
(
  flock 9
  uv run python -m graffiti prepare
  uv run pytest -q
) 9>hpc/logs/prepare.lock

PAIRS=$(uv run python -m graffiti list --pairs "$BASE" "${NEWS[@]}")
if [ -n "$SHARD" ]; then  # this task's share of the runs not saved yet (saved ones would make the shares uneven)
  PAIRS=$(echo "$PAIRS" | while read -r f e s; do [ -f "runs/${e}_s$s/model.pt" ] || echo "$f $e $s"; done |
          awk -v i="$SHARD" -v n="$SHARD_COUNT" '(NR - 1) % n == i')
  [ -n "$PAIRS" ] || { echo "array task $SHARD: nothing to train"; exit 0; }
fi
echo "== $(date -Is) training: $(echo "$PAIRS" | wc -l) runs (saved ones are skipped), $PARALLEL at a time"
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
uv run python -m graffiti list "$BASE" "${NEWS[@]}"
if [ -n "$SHARD" ]; then  # the plain job queued after the array compares and writes the report
  echo "== $(date -Is) array task $SHARD finished training"
  cp "hpc/logs/${SLURM_JOB_NAME:-sweep}-${SLURM_JOB_ID:-local}.out" "$LOGS/" 2>/dev/null || true
  exit 0
fi

echo "== $(date -Is) comparisons"
for new in "${NEWS[@]}"; do
  uv run python -m graffiti compare "$BASE" "$new" --autoracks --logos --out "$OUT"
  uv run python -m graffiti ensemble-compare "$BASE" "$new" --out "$OUT"   # 5-model ensembles (notes: "Seed ensemble")
done
{ echo "# Sweep: $NAME"
  echo
  echo "Commit $(git rev-parse --short HEAD); $(sed -n 's/^environment: //p' "$LOGS/environment.txt")."
  echo "Baseline $BASE; seeds $(uv run python -c 'from graffiti.config import SWEEP_SEEDS; print(", ".join(map(str, SWEEP_SEEDS)))')."
  echo "Decision rule: a candidate wins if coverage MAE drops with |Welch t| ≥ 2 and pooled"
  echo "IoU doesn't drop, or pooled IoU rises with |t| ≥ 2 and coverage MAE doesn't rise."
  echo
  echo "Also compare the 5-model ensembles (the final Model 2 is an ensemble): the 'Ensembles' table after each comparison."
  echo
  for new in "${NEWS[@]}"; do
    cat "$OUT/compare_$(basename "$BASE")_vs_$(basename "$new").md"; echo
    cat "$OUT/ensemble_$(basename "$BASE")_vs_$(basename "$new").md"; echo
  done
} > "$OUT/report.md"
echo "== $(date -Is) finished; report: $OUT/report.md"
cp "hpc/logs/${SLURM_JOB_NAME:-sweep}-${SLURM_JOB_ID:-local}.out" "$LOGS/" 2>/dev/null || true
