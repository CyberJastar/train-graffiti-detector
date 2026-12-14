#!/bin/bash
# Model 3 (marking output) on a local GPU: train sweep/model3 (5 seeds), then compare it with this machine's
# sweep/base5 into results/model3/. Saved runs are skipped, so rerunning resumes.
#   tmux new -s train
#   bash ~/train-graffiti-detector/hpc/train_model3.sh
#   (detach: Ctrl-b d; reattach: tmux attach -t train; or tail -f hpc/logs/model3.log)
# On the cluster instead: bash hpc/sweep.sh model3 sweep/base5 sweep/model3   (compared with the cluster GPU's own base5)
#
# Note: if systemd-logind has KillUserProcesses=yes (some desktop distributions turn it on), logging out kills tmux
# sessions too. Set KillUserProcesses=no in a /etc/systemd/logind.conf.d/ drop-in for runs to survive a logout.
cd "$(dirname "$0")/.." || exit 1
mkdir -p hpc/logs
set -o pipefail
{ uv run python -m graffiti train sweep/base5 \
  && uv run python -m graffiti train sweep/model3 \
  && uv run python -m graffiti compare sweep/base5 sweep/model3 --autoracks --logos --out results/model3 \
  && echo "done $(date -Is): results/model3/compare_base5_vs_model3.md"; } 2>&1 | tee -a hpc/logs/model3.log
