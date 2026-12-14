#!/bin/bash
# Run one tuning sweep on a single local GPU machine, like hpc/sweep.sh does on a cluster: one command updates the
# clone and starts the job in a detached tmux session, so it keeps running after you disconnect.
#
# From another computer (or on the GPU machine itself, without the ssh part):
#   ssh GPU_HOST 'bash ~/train-graffiti-detector/hpc/local_sweep.sh cnxtb sweep/base5 sweep/cnxtb'
#
#   bash local_sweep.sh NAME BASE NEW [NEW ...]
#
# What it does: git pull (fast-forward only) and uv sync, then in tmux session "sweep-NAME": prepare, tests, train BASE
# and each NEW (saved runs are skipped, so this machine's sweep/base5 is reused and a rerun resumes), compare and
# ensemble-compare each NEW with BASE -> results/local-NAME-<date>/report.md (same tables as the HPC report).
# Uses this machine's datasets/ as they are (no fetch-data). One run at a time.
#
# Watch it:   ssh -t GPU_HOST tmux attach -t sweep-NAME        (detach: Ctrl-b d)
#             ssh GPU_HOST tail -f train-graffiti-detector/hpc/logs/local-NAME.log
# Copy the results back when it's done (from your other computer's clone):
#   rsync -a GPU_HOST:train-graffiti-detector/results/local-NAME-\* results/
#   rsync -a GPU_HOST:train-graffiti-detector/runs/graf_cnxtb_v2_s\* runs/     # the new runs, if wanted
#
# Note: if systemd-logind has KillUserProcesses=yes (some desktop distributions turn it on), logging out kills tmux
# sessions too. Set KillUserProcesses=no in a /etc/systemd/logind.conf.d/ drop-in for runs to survive a logout.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"  # uv, when started over a non-interactive ssh
cd "$(dirname "$0")/.."
USAGE="usage: bash hpc/local_sweep.sh NAME BASE NEW [NEW ...]"

if [ "${1:-}" != "--run" ]; then  # ---------------------------------------------- launcher
  NAME=${1:?$USAGE}; BASE=${2:?$USAGE}; shift 2
  [ $# -gt 0 ] || { echo "$USAGE"; exit 1; }
  SESSION="sweep-$NAME"
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session $SESSION is already running: tmux attach -t $SESSION"; exit 1; }
  git pull --ff-only
  uv sync
  uv run python -m graffiti list "$BASE" "$@"   # checks the experiment names before starting
  if command -v nvidia-smi >/dev/null; then
    BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    [ "$BUSY" -eq 0 ] || echo "warning: $BUSY process(es) already on the GPU (nvidia-smi); training will share it"
  fi
  mkdir -p hpc/logs
  tmux new-session -d -s "$SESSION" bash hpc/local_sweep.sh --run "$NAME" "$BASE" "$@"
  echo "started tmux session $SESSION (commit $(git rev-parse --short HEAD))"
  echo "  attach: tmux attach -t $SESSION    log: tail -f $PWD/hpc/logs/local-$NAME.log"
  exit 0
fi

shift  # ------------------------------------------------------------------------- the job, inside tmux
NAME=$1; BASE=$2; shift 2
NEWS=("$@")
OUT=results/local-$NAME-$(date +%Y%m%d-%H%M)
LOG=hpc/logs/local-$NAME.log
mkdir -p "$OUT"
set +e -o pipefail  # the block below stops at its first error (set -e inside); this shell stays to log the result
{
  set -e
  echo "== $(date -Is) sweep $NAME on $(hostname): $BASE vs ${NEWS[*]}; commit $(git rev-parse --short HEAD)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
  uv run python -m graffiti prepare
  uv run pytest -q
  for e in "$BASE" "${NEWS[@]}"; do
    echo "== $(date -Is) training $e"
    uv run python -m graffiti train "$e"
  done
  echo "== $(date -Is) comparisons"
  for new in "${NEWS[@]}"; do
    uv run python -m graffiti compare "$BASE" "$new" --autoracks --logos --out "$OUT"
    uv run python -m graffiti ensemble-compare "$BASE" "$new" --out "$OUT"
  done
  { echo "# Local sweep: $NAME"
    echo
    echo "Commit $(git rev-parse --short HEAD); $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)."
    echo "Baseline $BASE; seeds $(uv run python -c 'from graffiti.config import SWEEP_SEEDS; print(", ".join(map(str, SWEEP_SEEDS)))')."
    echo "Decision rule: a candidate wins if coverage MAE drops with |Welch t| ≥ 2 and pooled"
    echo "IoU doesn't drop, or pooled IoU rises with |t| ≥ 2 and coverage MAE doesn't rise."
    echo
    for new in "${NEWS[@]}"; do
      cat "$OUT/compare_$(basename "$BASE")_vs_$(basename "$new").md"; echo
      cat "$OUT/ensemble_$(basename "$BASE")_vs_$(basename "$new").md"; echo
    done
  } > "$OUT/report.md"
  echo "== $(date -Is) done; report: $OUT/report.md"
} 2>&1 | tee -a "$LOG"
status=$?
[ $status -eq 0 ] || echo "== $(date -Is) FAILED (exit $status); see $LOG" | tee -a "$LOG"
exit $status
