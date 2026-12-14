#!/bin/bash
# Additional frames on a local GPU: train sweep/add_frames (5 seeds, main:train + sup:add), then compare it with this
# machine's sweep/base5 into results/add_frames/. Saved runs are skipped, so rerunning resumes.
#   tmux new -s train
#   bash ~/train-graffiti-detector/hpc/train_add_frames.sh
#   (detach: Ctrl-b d; reattach: tmux attach -t train; or tail -f hpc/logs/add_frames.log)
#
# Note: if systemd-logind has KillUserProcesses=yes (some desktop distributions turn it on), logging out kills tmux
# sessions too. Set KillUserProcesses=no in a /etc/systemd/logind.conf.d/ drop-in for runs to survive a logout.
cd "$(dirname "$0")/.." || exit 1
mkdir -p hpc/logs
set -o pipefail
{ uv run python -m graffiti train sweep/base5 \
  && uv run python -m graffiti train sweep/add_frames \
  && uv run python -m graffiti compare sweep/base5 sweep/add_frames --autoracks --logos --out results/add_frames \
  && echo "done $(date -Is): results/add_frames/compare_base5_vs_add_frames.md"; } 2>&1 | tee -a hpc/logs/add_frames.log
