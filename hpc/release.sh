#!/bin/bash
# Publish a results folder as a GitHub release: report.md as the release notes; tables/figures, run files and logs as
# zips; and the weights of every run (one asset each: ~93 MB for ResNet-34, ~353 MB for ConvNeXt-Base; 39 runs
# ≈ 3.9 GB for the retrain). Needs a GitHub login
# (gh auth login, or GH_TOKEN) and internet (login node, or hpc/release.slurm).
#   bash hpc/release.sh [TRAIN_JOB_ID]     # the id copies that job's complete Slurm log into the logs zip
# Defaults = the full retrain (hpc/retrain_all.sh). A sweep (hpc/sweep.sh) sets, in the environment:
#   OUT=results/sweep/<name>  RUNS="<run> <run> ..."  TAG=sweep-<name>-<date>  TITLE="..."  PREFIX=sweep_<name>
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
TRAIN_JOB=${1:-${TRAIN_JOB:-}}
OUT=${OUT:-results/retrain}
TAG=${TAG:-retrain-$(date +%Y%m%d-%H%M)}
TITLE=${TITLE:-Retrain, all experiments ($TAG)}
PREFIX=${PREFIX:-retrain}
[ -f "$OUT/report.md" ] || { echo "$OUT/report.md missing: the training job didn't finish"; exit 1; }
RUNS=${RUNS:-$(uv run python -c 'from graffiti import experiments; print(" ".join(r for es in experiments.all_experiments().values() for e in es for r in e.runs))')}

STAGE=$PWD/results/.release-$TAG   # on the project's filesystem: weights are hard-linked, not copied
mkdir -p "$STAGE"
trap 'rm -rf "$STAGE"' EXIT
[ -n "$TRAIN_JOB" ] && cp hpc/logs/*-"$TRAIN_JOB".out "$OUT/logs/" 2>/dev/null || true
(cd "$OUT" && zip -qr "$STAGE/${PREFIX}_results.zip" . -x 'logs/*')
(cd "$OUT" && zip -qr "$STAGE/${PREFIX}_logs.zip" logs)
for r in $RUNS; do
  [ -f "runs/$r/model.pt" ] || { echo "runs/$r/model.pt missing"; exit 1; }
  ln "runs/$r/model.pt" "$STAGE/$r.pt" 2>/dev/null || cp "runs/$r/model.pt" "$STAGE/$r.pt"
  # run files only (config, metrics, history, scored snapshots); contact-sheet PNGs (~12 MB each) are regenerated
  zip -qr "$STAGE/${PREFIX}_runs.zip" "runs/$r" -x '*/model.pt' -x '*/worst/*' -x '*.png' -x '*.jpg'
done
echo "uploading $(ls "$STAGE" | wc -l) assets ($(du -sh "$STAGE" | cut -f1)) as $TAG"
gh release create "$TAG" --title "$TITLE" --notes-file "$OUT/report.md" \
  --target "$(git rev-parse HEAD)" "$STAGE"/*.zip "$STAGE"/*.pt
echo "released $TAG: $(gh release view "$TAG" --json url -q .url)"
