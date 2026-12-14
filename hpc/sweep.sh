#!/bin/bash
# Run one tuning sweep (a baseline and its candidates) on the cluster and publish it as a GitHub release, like
# hpc/retrain_all.sh does for the full retrain.
#
# Run on the LOGIN node (it needs internet for git, uv and Hugging Face), from any folder:
#
#   bash sweep.sh [-d WORKDIR] NAME BASE NEW [NEW ...]
#   bash sweep.sh schedule sweep/base5 sweep/sched40 sweep/sched60 sweep/sched100       # LR schedule
#   DATA_REVISION=labels-v3-add SHARDS=2 bash sweep.sh addframes sweep/base5 sweep/add_frames sweep/add7_018   # extra frames, 2 GPUs
#   DATA_REVISION=labels-v3-add SHARDS=3 bash sweep.sh augment sweep/base5 sweep/aug_strong sweep/aug_strong_long   # augmentation
#   DATA_REVISION=labels-v3-add SHARDS=2 TIME=12:00:00 bash sweep.sh cnxtb sweep/base5 sweep/cnxtb sweep/cnxtb_lr1e4   # larger encoder
#
# Default WORKDIR: $HOME/train-graffiti-detector (the clone hpc/retrain_all.sh made). Logins as in retrain_all.sh
# (gh auth login and hf auth login once, or GH_TOKEN / HF_TOKEN). To get this script before the first clone:
#   gh api repos/CyberJastar/train-graffiti-detector/contents/hpc/sweep.sh -H "Accept: application/vnd.github.raw" > sweep.sh
#
# TIME=HH:MM:SS (default: sweep.slurm's 8 h) sets the time limit of the training job(s), e.g. for big encoders.
# SHARDS=n (default 1) splits the training across n GPUs: a job array, one GPU per task, then one plain job that scores
# and compares once every task has succeeded (details in hpc/sweep.slurm).
#
# It updates the clone, installs the environment, downloads the data at revision $DATA_REVISION, then submits two jobs:
#   hpc/sweep.slurm   GPU check (hpc/gpu_env.sh), prepare, tests, the runs (2 at a time on an H100; saved runs are
#                     skipped), comparisons -> results/sweep/NAME/report.md
#   hpc/release.slurm GitHub release "sweep-NAME-<date>": report, tables, logs, run files and the weights of every run
#                     in the sweep; starts only if the first job succeeds.
# If compute nodes have no internet, add  NO_RELEASE_JOB=1  and run the printed release command on the login node
# once the sweep job is done.
set -euo pipefail
REPO=CyberJastar/train-graffiti-detector
DATA_REVISION=${DATA_REVISION:-labels-v3}
WORKDIR=$HOME/train-graffiti-detector
if [ "${1:-}" = "-d" ]; then WORKDIR=${2:?-d needs a folder}; shift 2; fi
USAGE="usage: bash sweep.sh [-d WORKDIR] NAME BASE NEW [NEW ...]"
NAME=${1:?$USAGE}; BASE=${2:?$USAGE}; shift 2
[ $# -gt 0 ] || { echo "$USAGE"; exit 1; }
NEWS=("$@")
export PATH="$HOME/.local/bin:$PATH"
export GIT_TERMINAL_PROMPT=0; unset SSH_ASKPASS  # fail with a message instead of asking for a password
command -v gh >/dev/null || { echo "gh (GitHub CLI) not found: module load gh, or install it to ~/.local/bin"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "GitHub: run  gh auth login  (or export GH_TOKEN) first"; exit 1; }
if ! command -v uv >/dev/null; then
  echo "installing uv to ~/.local/bin"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
fi

if [ -d "$WORKDIR/.git" ]; then
  # git itself has no GitHub login; borrow gh's for this one command (nothing is written to ~/.gitconfig)
  git -C "$WORKDIR" -c credential.helper= -c credential.helper='!gh auth git-credential' pull --ff-only
else
  gh repo clone "$REPO" "$WORKDIR"
fi
cd "$WORKDIR"
uv sync
uv run python -c "from huggingface_hub import whoami; print('Hugging Face:', whoami()['name'])" ||
  { echo "Hugging Face: run  uvx --from huggingface_hub hf auth login  (or export HF_TOKEN) first"; exit 1; }
uv run python -m graffiti fetch-data --revision "$DATA_REVISION"
mkdir -p hpc/logs && echo "$DATA_REVISION" > hpc/logs/data_revision.txt

# every run of the sweep (baseline + candidates, all seeds): checks the experiment names now, on the login node, and
# tells the release which weights to upload
RUNS=$(uv run python -m graffiti list --pairs "$BASE" "${NEWS[@]}" | awk '{print $2 "_s" $3}' | tr '\n' ' ')
[ -n "$RUNS" ] || { echo "no runs listed for $BASE ${NEWS[*]}"; exit 1; }
echo "sweep $NAME: $(echo $RUNS | wc -w) runs ($BASE vs ${NEWS[*]})"

SHARDS=${SHARDS:-1}
TIME_OPT=(${TIME:+--time=$TIME})  # TIME=12:00:00 overrides sweep.slurm's 8 h limit for the training job(s)
if [ "$SHARDS" -gt 1 ]; then
  ARRAY=$(sbatch --parsable --job-name="sweep-$NAME" --array=0-$((SHARDS - 1)) "${TIME_OPT[@]}" hpc/sweep.slurm "$NAME" "$BASE" "${NEWS[@]}")
  echo "training:    $ARRAY   ($SHARDS array tasks, one GPU each; squeue -j $ARRAY; logs: hpc/logs/sweep-$NAME-<task job id>.out)"
  TRAIN=$(sbatch --parsable --job-name="sweep-$NAME-compare" --dependency=afterok:"$ARRAY" --kill-on-invalid-dep=yes \
          hpc/sweep.slurm "$NAME" "$BASE" "${NEWS[@]}")
  echo "compare job: $TRAIN   (after every array task succeeds; log: hpc/logs/sweep-$NAME-compare-$TRAIN.out)"
else
  TRAIN=$(sbatch --parsable --job-name="sweep-$NAME" "${TIME_OPT[@]}" hpc/sweep.slurm "$NAME" "$BASE" "${NEWS[@]}")
  echo "sweep job:   $TRAIN   (squeue -j $TRAIN; log: hpc/logs/sweep-$NAME-$TRAIN.out)"
fi

# settings for hpc/release.sh, passed through the environment (sbatch --export can't carry the spaces in RUNS)
export OUT=results/sweep/$NAME RUNS PREFIX=sweep_$NAME
export TAG=sweep-$NAME-$(date +%Y%m%d-%H%M)
export TITLE="Sweep $NAME: $BASE vs ${NEWS[*]} ($TAG)"
if [ -z "${NO_RELEASE_JOB:-}" ]; then
  REL=$(sbatch --parsable --job-name="sweep-$NAME-release" --dependency=afterok:"$TRAIN" --export=ALL,TRAIN_JOB="$TRAIN" \
        hpc/release.slurm)
  echo "release job: $REL   (runs after $TRAIN succeeds; tag $TAG)"
else
  echo "no release job: when $TRAIN is done, run on the login node, in $WORKDIR:"
  echo "  OUT='$OUT' RUNS='$RUNS' PREFIX='$PREFIX' TAG='$TAG' TITLE='$TITLE' bash hpc/release.sh $TRAIN"
fi
