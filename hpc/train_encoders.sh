#!/bin/bash
# Encoder comparison on a local GPU: ResNet-50, then ConvNeXt-Tiny, 3 seeds each. Saved runs are skipped.
#   tmux new -s train
#   bash ~/train-graffiti-detector/hpc/train_encoders.sh
#   (detach: Ctrl-b d; reattach: tmux attach -t train; or tail -f hpc/logs/encoders.log)
#
# Note: if systemd-logind has KillUserProcesses=yes (some desktop distributions turn it on), logging out kills tmux
# sessions too. Set KillUserProcesses=no in a /etc/systemd/logind.conf.d/ drop-in for runs to survive a logout.
cd "$(dirname "$0")/.." || exit 1
mkdir -p hpc/logs
{ uv run python -m graffiti train encoder_r50 && uv run python -m graffiti train encoder_convnext; } 2>&1 | tee hpc/logs/encoders.log
