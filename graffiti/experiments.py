"""Experiments: a config, its training data and its seeds. Each seed is one run, saved as runs/<name>_s<seed>/.

    exp = Experiment("graf_r34_crop768", config=GraffitiConfig(crop=(768, 768)))   # seeds: config.SEEDS
    train(exp)              # trains the seeds that aren't saved yet, so it's safe to rerun after an interruption
    scores = score(exp)     # {run name: summary}, scored on val

Each file in experiments/ defines EXPERIMENT (or a list, EXPERIMENTS), and `load("crop768")` imports it. The tuning
sweeps live in experiments/sweep/ (`load("sweep/sched60")`, 5 seeds each) and aren't part of all_experiments().
The same file works in the notebook, from the CLI and on a cluster (`python -m graffiti train crop768 --seed 124`).

labels="v1" trains on one of the saved label versions (paths.LABEL_VERSIONS). score(exp) scores against the same
version by default, so a run is judged on the labels it learned from; pass labels="v3" or "current" to use others.
"""
import importlib.util
import time
from dataclasses import dataclass, field

from . import paths
from .config import SEEDS, CarConfig, GraffitiConfig
from .data import label_name, label_version, labels_fingerprint, resolve, use_labels
from .runs import check_saved_config, run_done


@dataclass
class Experiment:
    name: str  # run-name prefix: runs are <name>_s<seed> (or just <name> with seed_suffix=False)
    config: object = None  # GraffitiConfig / CarConfig (None = defaults); the seed is set per run
    model: str = "graffiti"  # "graffiti" (Model 2) or "car" (Model 1)
    train: tuple = ("main:train",)  # data sources, see graffiti.data.resolve
    val: tuple = ("main:val",)  # () = no validation (final retrain: trains to config.stop_epoch)
    labels: str = None  # main-dataset label version to train on: "v1"/"v2"/"v3" or an exported-labels file name; None = current
    seeds: tuple = SEEDS  # the same 3 seeds for every experiment (config.SEEDS)
    seed_suffix: bool = True
    description: str = ""
    tags: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if self.model not in ("graffiti", "car"):
            raise ValueError(f"model must be 'graffiti' or 'car', not {self.model!r}")
        cls = GraffitiConfig if self.model == "graffiti" else CarConfig
        self.config = cls.coerce(self.config)
        self.train, self.val, self.seeds = tuple(self.train), tuple(self.val), tuple(self.seeds)

    def run_name(self, seed):
        return f"{self.name}_s{seed}" if self.seed_suffix else self.name

    @property
    def runs(self):
        return [self.run_name(s) for s in self.seeds]

    def config_for(self, seed):
        return self.config.replace(seed=seed)


def load(name_or_path):
    """Experiments from experiments/<name>.py (or a path): a list, since a file may define several."""
    p = paths.EXPERIMENTS / f"{name_or_path}.py"
    if not p.exists():
        from pathlib import Path
        p = Path(name_or_path)
    if not p.exists():
        avail = sorted(q.stem for q in paths.EXPERIMENTS.glob("*.py") if not q.stem.startswith("_"))
        raise FileNotFoundError(f"no experiment {name_or_path!r}; available: {avail}")
    spec = importlib.util.spec_from_file_location(f"experiments.{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exps = getattr(mod, "EXPERIMENTS", None) or [getattr(mod, "EXPERIMENT")]
    return list(exps)


def all_experiments():
    return {q.stem: load(q) for q in sorted(paths.EXPERIMENTS.glob("*.py")) if not q.stem.startswith("_")}


def sweep_experiments():
    """Tuning sweeps in experiments/sweep/ (5 seeds each), keyed like the CLI names them
    ("sweep/sched60"). Kept out of all_experiments(), so hpc/retrain_all never trains or lists them."""
    folder = paths.EXPERIMENTS / "sweep"
    return {f"sweep/{q.stem}": load(q) for q in sorted(folder.glob("*.py")) if not q.stem.startswith("_")}


def train(exp, seeds=None, log_every=1):
    """Train each seed of `exp` that isn't saved yet. Saved runs are checked against the experiment's config and
    training frames (a mismatch raises) and skipped. Returns the run names."""
    from .car import train_car
    from .seg import train_graffiti

    seeds = exp.seeds if seeds is None else tuple(seeds)
    with use_labels(exp.labels):  # training data, its masks and early stopping all use the experiment's label version
        train_stems = resolve(exp.train)
        val_stems = resolve(exp.val) if exp.val else None
        fp = labels_fingerprint(train_stems)
        for seed in seeds:
            name, cfg = exp.run_name(seed), exp.config_for(seed)
            if run_done(name):
                for note in check_saved_config(name, cfg.to_dict(), train_stems, fp):
                    print("note:", note)
                print(f"{name}: already saved, skipping")
                continue
            t0 = time.time()
            print(f"\n=== {name}: {len(train_stems)} train frames ({' + '.join(exp.train)}), seed {seed}, "
                  f"labels {label_name(exp.labels)}", flush=True)
            fn = train_graffiti if exp.model == "graffiti" else train_car
            fn(cfg, train_stems, val_stems, run_name=name, log_every=log_every,
               extra={"experiment": exp.name, "train_sources": list(exp.train), "labels": label_name(exp.labels),
                      "labels_file": label_version(exp.labels) or "export.json", "train_labels_fingerprint": fp})
            print(f"=== {name}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return [exp.run_name(s) for s in seeds]


def score(exp, seeds=None, labels="experiment"):
    """{run name: summary} for each seed (Model 2 only), scored on val against the labels the experiment trained on
    (labels="experiment", the default), or against another version: labels="v3", "current", ..."""
    from .contact import score_run
    if exp.model != "graffiti":
        raise ValueError("score() is for Model 2 runs; Model 1 is evaluated in graffiti.analysis")
    v = (exp.labels or "current") if labels == "experiment" else labels
    return {exp.run_name(s): score_run(exp.run_name(s), labels=v) for s in (exp.seeds if seeds is None else seeds)}


def train_and_score(exp, seeds=None):
    train(exp, seeds)
    return score(exp, seeds)
