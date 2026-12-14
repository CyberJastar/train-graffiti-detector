"""Where everything lives.

Every path is relative to the project root (the folder that holds graffiti/), not the current working directory, so
the notebook, the CLI and cluster jobs all find the same files. Set GRAFFITI_ROOT to use a different root.

    datasets/   source data: frames and Label Studio exports. Training never writes here.
    build/      masks and frames derived from datasets/ by `python -m graffiti prepare`. Safe to delete.
    runs/       one folder per trained model: config, metrics, history, weights and scores
    figures/    saved plots
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GRAFFITI_ROOT", Path(__file__).resolve().parent.parent))

DATASETS = ROOT / "datasets"
MAIN = DATASETS / "main"  # images/<stem>.png, export.json, mapping.csv, splits.csv, exported-labels/<version>.json
# The labels changed during the project, so every version that models were trained on is kept as its own Label Studio
# export in datasets/main/exported-labels/, named after its newest annotation. `prepare` builds each one into
# build/labels/<version>/masks. datasets/main/export.json holds the latest labels ("current").
# Anything that takes labels= accepts a short name below, an export file name, or "current".
EXPORTED_LABELS = MAIN / "exported-labels"
LABEL_VERSIONS = {
    "v1": "2026-11-22_0149",  # the first full labeling
    "v2": "2026-11-23_1506",  # graffiti refilled on frames 204 and 029; 55 car masks cleaned (hoppers, bottom pipe)
    "v3": "2026-11-24_1332",  # 87 hopper car masks redrawn; graffiti unchanged
}

# The Hugging Face dataset that holds datasets/. `python -m graffiti fetch-data` downloads it.
HF_DATASET = os.environ.get("GRAFFITI_HF_DATASET", "CyberJastar/train-graffiti-coverage")

BUILD = ROOT / "build"
MAIN_MASKS = BUILD / "main" / "masks"  # <stem>__<class>.png, 0/255; no file for an empty class
LABEL_MASKS = BUILD / "labels"  # <version>/masks/<stem>__<class>.png
SUPPLEMENTAL = BUILD / "supplemental"  # images/, masks/, frames.csv (Model 2 training only)
SYNTHETIC = BUILD / "synthetic"  # images/, masks/, frames.csv, pastes.csv, config.json

# Set GRAFFITI_RUNS=runs-hpc to read runs downloaded from a cluster release instead of local ones
RUNS = ROOT / os.environ.get("GRAFFITI_RUNS", "runs")
FIGURES = ROOT / "figures"
EXPERIMENTS = ROOT / "experiments"

# Extra frames used for training only: batch name -> folder in datasets/ (holding images/ and export.json).
# The batch name becomes part of each frame's stem, sup_<batch>_<image>.
SUPPLEMENTAL_BATCHES = {"bush": "autorack-bush", "add": "additional-frames"}
