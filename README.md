# Train graffiti coverage

How much of a rail car is covered in graffiti, measured from a single side-on photo.

Two segmentation models work together:

- **Model 1** finds the rail car (C). It's a U-Net with a ResNet-34 encoder that sees whole frames at full resolution.
- **Model 2** finds the graffiti (G). It's a U-Net trained on random 512 px crops that predicts whole frames. The final
  version uses a ConvNeXt-Base encoder and averages 5 seeds (an ensemble).
- **Coverage** is the share of the car covered by graffiti, |G ∩ C| / |C|. Accuracy is reported as the mean absolute
  error (MAE) against hand-labeled coverage, in percentage points (pp).

## Results

Both masks predicted, no labels used at prediction time (`tools/e2e_eval.py`). 95% confidence intervals come from
bootstrapping over cars.

| Split | Cars | Coverage MAE | Graffiti IoU |
|---|---|---|---|
| Val | 60 | 0.56 pp (0.38–0.77) | 0.906 |
| Test | 29 | 2.08 pp (0.57–4.85) | 0.836 |

One test car accounts for most of the test error. Without it, the test MAE is 0.79 pp.

## Quick start

`main.ipynb` runs the whole project from a fresh clone. It downloads the dataset, trains every experiment and
evaluates each one, finishing with the numbers above.

**You'll need:**

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned dependencies.
- A GPU for training: NVIDIA (CUDA) on Linux, or Apple Silicon (MPS) on macOS. On Linux, uv installs the CUDA 13.2
  build of PyTorch. On macOS it installs the standard build, which supports MPS.
- About 1 GB of disk for the dataset, plus roughly 100 MB (ResNet-34) to a few hundred MB (ConvNeXt-Base) per trained
  model.

**Steps:**

```bash
git clone https://github.com/CyberJastar/train-graffiti-detector.git
cd train-graffiti-detector
uv sync          # creates .venv with the pinned versions and installs the graffiti/ package
```

Then open `main.ipynb`, select the `.venv` kernel, and run the cells from top to bottom.

- **The dataset** is downloaded in the first section, from Hugging Face. If the dataset is private, log in once with a
  token that has read access (`uv run hf auth login`, or set `HF_TOKEN`).
- **Training takes days on one GPU.** There are 91 runs in total. On an RTX 4090, a ResNet-34 graffiti model takes
  about 10–15 minutes per seed, a car model about 35 minutes, and a ConvNeXt-Base model several times longer.
- **It's safe to stop and restart.** Seeds already saved in `runs/` are skipped. Before skipping one, the code checks
  that its settings and training frames match the experiment, and raises an error if they don't.
- **Expect small differences from the numbers above.** The same seed trains slightly differently on different GPUs.

### Skipping training with released weights

Trained weights from earlier runs are published as [GitHub releases](https://github.com/CyberJastar/train-graffiti-detector/releases).
To use them instead of training, download a release into `runs/` with the [GitHub CLI](https://cli.github.com/) before
running the notebook:

```bash
gh release list                                                  # available releases
bash tools/fetch_release.sh <tag> runs                           # runs + weights -> runs/, report -> results/<tag>/
ONLY='graf_cnxtb_v2_s*' bash tools/fetch_release.sh <tag> runs   # only the weights of matching runs
```

The notebook then reuses those runs instead of training them. Without the `runs` argument, sweep releases unpack into
`runs-hpc/` so they can't overwrite local runs with the same names.

## How the experiments are judged

- **Val chooses, test is scored once.** Every decision is made on the validation set. The test set is only used in
  the notebook's last section.
- **Several seeds per config.** Each experiment trains 3 seeds (124, 128, 171). The tuning sweeps train 5 (adding 79
  and 88). The seeds were drawn at random before any training.
- **Comparisons are mean ± sd over seeds, with Welch's t.** Roughly, |t| ≳ 3 is a clear difference and 1.5–3 is
  suggestive.
- **The rule for a win is fixed in advance.** A sweep candidate wins only if it lowers coverage MAE with |t| ≥ 2 without
  lowering pooled IoU, or raises pooled IoU with |t| ≥ 2 without raising coverage MAE. Otherwise the simpler config
  stays.
- **Model 2 is scored on the car plus a 20 px margin.** Graffiti on neighboring cars isn't labeled, so it's ignored.

## Data

The data lives in the Hugging Face dataset
[CyberJastar/train-graffiti-coverage](https://huggingface.co/datasets/CyberJastar/train-graffiti-coverage) and is
downloaded into `datasets/`. The dataset card there has the details.

| Folder | What it holds |
|---|---|
| `datasets/main/` | 301 labeled frames, one car each. Split 70/20/10 (212 train / 60 val / 29 test), stratified by whether the car has graffiti and fixed in `splits.csv` |
| `datasets/autorack-bush/` | 14 extra autorack frames, partly hidden by a bush. Train only |
| `datasets/additional-frames/` | 33 frames from a second recording session, picked for the model's blind spots. Train only |

Frames were labeled in Label Studio with three classes: `train_car`, `graffiti` and `marking` (official markings, logos
and reporting marks). Markings aren't predicted. They count as "not graffiti", and their masks measure how often the
model mistakes a marking for graffiti.

### Label versions

The labels were cleaned up twice, and every version is kept in `datasets/main/exported-labels/`. Experiments say which
version they train on, and each run is scored against the labels it was trained on unless told otherwise.

| Version | What changed |
|---|---|
| v1 | The first full labeling |
| v2 | Graffiti on two frames refilled to match the gap rule below; 55 car masks cleaned (mostly hoppers and the bottom pipe) |
| v3 | 87 hopper car masks redrawn. Graffiti is the same as v2 |

### Labeling conventions

**Car (Model 1):**

- The top edge is the paintable side only. The roof, roof walkway and braces are left out. On covered hoppers the
  edge is the eave seam. Sharply curved roofs stop under the brace feet.
- The ends go to the outer edge of the car.
- An underframe pipe is included when it's flush with the side sheet, and left out when it hangs lower with a visible
  gap.

**Graffiti (Model 2):**

- The mask covers the space a piece occupies, with its outline hugging the paint (no margin of bare car).
- Gaps the size of a letter are filled. Gaps the size of a word are left open.
- Faint or faded tags, chalk and paint-stick writing all count.
- Styled lettering is graffiti, even when it spells a railroad name. Plain block text that acts as a reporting mark is
  a marking, even if it's hand-painted.

## Repository layout

```
main.ipynb       the whole project end to end: data, training, evaluation
graffiti/        the package: data loading, models, training, scoring, comparisons, plots, CLI
experiments/     one file per experiment: its config, training data and seeds
  sweep/         the tuning sweeps (5 seeds each)
tools/           end-to-end evaluation, release download, relabeling utilities
hpc/             Slurm jobs that train the same experiments on a cluster
tests/           checks that the code still reproduces saved runs
datasets/        downloaded from Hugging Face (not in git)
build/           masks and derived frames, rebuilt from datasets/ by `prepare` (not in git)
runs/<name>/     one folder per trained model: config.json, metrics.json, history.csv, model.pt, scores (not in git)
results/         comparison reports and caches written by the notebook and the CLI (not in git)
```

## Command line

Every step in the notebook also runs from the command line:

```bash
uv run python -m graffiti fetch-data                 # download the dataset into datasets/ (--revision pins a tag)
uv run python -m graffiti prepare                    # build masks into build/ (cheap to rerun)
uv run python -m graffiti list                       # every experiment and which of its seeds are trained
uv run python -m graffiti train graffiti_v2          # train an experiment's missing seeds
uv run python -m graffiti train sweep/cnxtb --seed 124   # one seed of a sweep experiment
uv run python -m graffiti score graffiti_v2          # score Model 2 runs on val
uv run python -m graffiti compare sweep/base5 sweep/cnxtb --autoracks --logos   # seed comparison with Welch t
uv run python -m graffiti ensemble-compare sweep/base5 sweep/cnxtb              # 5-model ensemble comparison
uv run python -m graffiti car-compare car_v1 car_v2 car_v3                      # Model 1 across label versions
uv run tools/e2e_eval.py --car car_r34_v3_s124 --graf graf_cnxtb_v2_s124 ... --splits val test   # final evaluation
uv run pytest -q                                     # tests (add --runslow for the ones that load weights)
```

### Writing an experiment

An experiment is a small Python file in `experiments/`. Everything not set explicitly uses the baseline defaults in
`graffiti/config.py`:

```python
from graffiti.config import GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment(
    "graf_r34_crop768",                       # runs are saved as runs/graf_r34_crop768_s<seed>/
    labels="v1",                              # label version to train and score on
    config=GraffitiConfig(crop=(768, 768)),   # what changes vs. the baseline
    train=("main:train",),                    # training data, see below
)
```

Training data sources:

- `main:train`, `main:val`, `main:test`: a split of the main dataset.
- `main:train@0.25`: a fixed 25% of train (nested, used for the learning curve).
- `sup:bush`, `sup:add`: a supplemental batch.
- `syn`: copy-paste synthetic frames made from train.
- `run:<name>:train`: exactly the frames a saved run used.

### On a Slurm cluster

The `hpc/` jobs train the same experiment files. Edit the `#SBATCH` lines (partition, account, time) for your cluster
first.

```bash
uv sync && uv run python -m graffiti fetch-data && uv run python -m graffiti prepare   # once, on the login node
sbatch --array=0-2 hpc/train.slurm crop768 124 128 171                                # one seed per array task
```

- `hpc/retrain_all.sh` trains every experiment in `experiments/`, writes the comparisons, and publishes the results
  and weights as a GitHub release.
- `hpc/sweep.sh` does the same for a tuning sweep.

Both check that PyTorch can use the GPU before training. If the cluster's NVIDIA driver is too old for CUDA 13.2, they
fall back to a CUDA 12.6 build. Finished seeds are skipped, so it's safe to resubmit.

## License

The code is under the [MIT license](LICENSE). The dataset (images and annotations) is under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see the
[dataset card](https://huggingface.co/datasets/CyberJastar/train-graffiti-coverage) for what it covers and how to cite
it.
