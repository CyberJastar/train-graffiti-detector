# User guide

This project measures how much of a rail car is covered in graffiti, from a single side-on photo. One model finds
the car, a second finds the graffiti, and coverage is the share of the car that's graffiti. `main.ipynb` walks
through all of it: downloading the data, training every model, and evaluating the results.

## 1. What you need

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.12 and every dependency
  for you.
- A GPU for training: NVIDIA (CUDA) on Linux, or Apple Silicon on macOS. The notebook uses whichever it finds.
- About 1 GB of disk space for the dataset, plus a few GB for trained models.

## 2. Set up

Unzip the folder, open a terminal inside it, and install the environment:

```bash
uv sync
```

This creates a `.venv` folder with the exact package versions the project was built with.

## 3. The data

The photos and their labels are in a Hugging Face dataset,
[CyberJastar/train-graffiti-coverage](https://huggingface.co/datasets/CyberJastar/train-graffiti-coverage). You
don't need to download it yourself, or log in: the notebook's first section downloads it.

## 4. Run the notebook

Open `main.ipynb` and select the project's `.venv` as the kernel. VS Code and PyCharm both detect it. If you'd
rather use Jupyter in the browser:

```bash
uv run --with jupyter jupyter lab main.ipynb
```

Then run the cells from top to bottom. Each section starts with a short explanation of what it does and why.

| Section | What happens |
|---|---|
| 0 | Downloads the dataset and builds the masks |
| 1 | Trains and evaluates the car model |
| 2–3 | Trains the baseline graffiti model and evaluates both models together |
| 4–6 | The improvement attempts and tuning experiments |
| 7 | Picks the final graffiti model |
| 8 | Final evaluation on the test set |

## Good to know

- **Full training can take days.** There are 91 training runs. On an RTX 4090, most take 10–35 minutes each, and the
  largest models take several times longer. Lower spec or older GPUs will take longer.
- **You can stop and restart at any time.** Models that are already trained are saved in `runs/` and skipped the next
  time, so the notebook picks up where it left off.
- **Results will be close to the reported ones, not identical.** Training differs slightly between GPUs.
- More detail (the command line, the labeling rules, running on a cluster) is in `README.md`.
