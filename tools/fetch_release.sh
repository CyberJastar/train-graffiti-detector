#!/bin/bash
# Download a release made by hpc/release.sh into this project: run files + weights into a runs folder, report and
# tables into results/<tag>/. The notebook and the CLI then use those runs like any trained locally.
#   bash tools/fetch_release.sh retrain-20261125-0830            # -> runs/
#   bash tools/fetch_release.sh sweep-schedule-20261126-0900     # -> runs-hpc/ (read with GRAFFITI_RUNS=runs-hpc)
#   bash tools/fetch_release.sh TAG DEST                         # any other folder
#   ONLY='graf_r34_v2_s*' bash tools/fetch_release.sh TAG        # only the weights of runs matching the pattern
# Sweep releases default to runs-hpc/: the same seed trains differently on the cluster's GPU, and the sweep's baseline
# runs (graf_r34_v2_s124/128/171) have the same names as local runs in runs/.
set -euo pipefail
TAG=${1:?usage: tools/fetch_release.sh TAG [DEST]   (gh release list)}
case "$TAG" in sweep-*) DEFAULT_DEST=runs-hpc ;; *) DEFAULT_DEST=runs ;; esac
DEST=${2:-$DEFAULT_DEST}
cd "$(dirname "$0")/.."
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
if [ -n "${ONLY:-}" ]; then
  gh release download "$TAG" --dir "$TMP" -p '*.zip' -p "$ONLY.pt"   # run files of every run, weights of these only
else
  gh release download "$TAG" --dir "$TMP"
fi
# asset names: <prefix>_runs.zip / _results.zip (prefix "retrain" or "sweep_<name>"), <run>.pt, and optionally _logs.zip
one() { local f=("$TMP"/*_"$1".zip); [ -f "${f[0]}" ] || { echo "no *_$1.zip in release $TAG"; exit 1; }; echo "${f[0]}"; }
mkdir -p "$TMP/unpacked" "$DEST"
unzip -qo "$(one runs)" -d "$TMP/unpacked"   # holds runs/<run>/...
cp -a "$TMP/unpacked/runs/." "$DEST/"
for f in "$TMP"/*.pt; do [ -e "$f" ] || continue; r=$(basename "$f" .pt); mkdir -p "$DEST/$r"; mv "$f" "$DEST/$r/model.pt"; done
mkdir -p "results/$TAG"
unzip -qo "$(one results)" -d "results/$TAG"
logs=("$TMP"/*_logs.zip)  # the published releases have no log archive; newer ones from hpc/release.sh do
if [ -f "${logs[0]}" ]; then unzip -qo "${logs[0]}" -d "results/$TAG"; fi
echo "$DEST/: $(ls "$DEST" | wc -l) runs; report: results/$TAG/report.md"
