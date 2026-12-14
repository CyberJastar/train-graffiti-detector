#!/bin/bash
# Retrain every experiment (39 runs: 13 experiments x seeds 124, 128, 171), compare them, and publish the results and
# all weights as a GitHub release.
#
# Run ONCE on the LOGIN node (it needs internet for git, uv and Hugging Face), from any folder:
#
#   gh auth login                    # once: GitHub.com, HTTPS, "Login with a web browser" (paste the code on any device)
#   uvx --from huggingface_hub hf auth login # once: a Hugging Face token with read access to CyberJastar/train-graffiti-coverage
#   gh api repos/CyberJastar/train-graffiti-detector/contents/hpc/retrain_all.sh -H "Accept: application/vnd.github.raw" > retrain_all.sh
#   bash retrain_all.sh [WORKDIR]    # default WORKDIR: $HOME/train-graffiti-detector
#
# It clones (or updates) the repo, installs the environment, downloads the data at revision $DATA_REVISION, then
# submits two jobs: hpc/retrain_all.slurm (prepare, tests, 39 training runs on 1 GPU, comparisons; ~10–14 h) and
# hpc/release.slurm (the GitHub release; starts only if the first job succeeds).
# If compute nodes have no internet, add  NO_RELEASE_JOB=1  and run  bash hpc/release.sh <train job id>  on the login
# node once the training job is done.
# Instead of the two logins you can export GH_TOKEN (fine-grained PAT for this repo, Contents: read/write) and HF_TOKEN.
# Both logins are stored in your home folder, which the compute nodes share, so the release job can use them too.
set -euo pipefail
REPO=CyberJastar/train-graffiti-detector
DATA_REVISION=${DATA_REVISION:-labels-v3}
WORKDIR=${1:-$HOME/train-graffiti-detector}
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

TRAIN=$(sbatch --parsable hpc/retrain_all.slurm)
echo "training job: $TRAIN   (squeue -j $TRAIN; log: hpc/logs/retrain-all-$TRAIN.out)"
if [ -z "${NO_RELEASE_JOB:-}" ]; then
  REL=$(sbatch --parsable --dependency=afterok:"$TRAIN" --export=ALL,TRAIN_JOB="$TRAIN" hpc/release.slurm)
  echo "release job:  $REL   (runs after $TRAIN succeeds)"
else
  echo "no release job: when $TRAIN is done, run on the login node:  bash hpc/release.sh $TRAIN"
fi
