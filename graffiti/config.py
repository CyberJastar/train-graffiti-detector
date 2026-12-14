"""Hyperparameters (one dataclass per model) and process-wide settings: device, precision and seeds.

Every config field is saved in runs/<name>/config.json, so each run records exactly how it was trained. Experiments
change a setting with `GraffitiConfig(crop=(768, 768))` or `cfg.replace(seed=1)`.
"""
import random
from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import torch

# Every experiment trains one run per seed and reports the mean ± sd over them. The seeds were drawn at random
# (`secrets.SystemRandom().sample(range(1, 501), 3)`) before training, so none was picked by hand or after seeing a
# result. SEED is the default for single runs and for bootstrapping.
# Randomness that defines the data (the learning-curve subsets, the synthetic frames) has its own fixed seed, 0, so
# every run sees the same data.
SEEDS = (124, 128, 171)
SEED = SEEDS[0]
# The tuning sweeps (experiments/sweep/) use 5 seeds: the 3 above plus 2 more, drawn the same way before any sweep ran
SWEEP_SEEDS = SEEDS + (79, 88)
PAD_MULTIPLE = 32  # whole frames are padded to a multiple of 32, since the U-Net halves the resolution 5 times
CLASSES = ["graffiti", "marking", "train_car"]  # the mask files on disk
GRAFFITI_CHANNELS = ["graffiti"]  # Model 2's output; Model 3 (GraffitiConfig.marking_head) adds a "marking" output
MODEL3_CHANNELS = ["graffiti", "marking"]
AMP_DTYPE = torch.bfloat16


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "mps", None) is not None and torch.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class _Config:
    """Helpers shared by both configs. The field order is the key order in config.json."""

    def to_dict(self):
        return asdict(self)

    def replace(self, **changes):
        return replace(self, **changes)

    @classmethod
    def coerce(cls, cfg=None, **overrides):
        """Build a config from None, a dict (missing keys take the defaults) or an existing config, plus overrides."""
        if cfg is None:
            cfg = cls()
        elif isinstance(cfg, dict):
            known = {f.name for f in fields(cls)}
            unknown = set(cfg) - known
            if unknown:
                raise KeyError(f"unknown {cls.__name__} field(s): {sorted(unknown)}")
            cfg = cls(**cfg)
        return replace(cfg, **overrides) if overrides else cfg


@dataclass(frozen=True)
class GraffitiConfig(_Config):
    """Model 2 (graffiti segmentation). The defaults are the baseline every experiment is compared against."""
    encoder: str = "resnet34"
    crop: tuple = (512, 512)  # random training crop (h, w); smaller frames are padded, and the loss ignores the padding
    crops_per_frame: int = 4
    center_p: tuple = (0.4, 0.4, 0.2)  # chance a crop is centered on a graffiti pixel / a car pixel / anywhere
    batch_size: int = 8
    val_batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    epochs: int = 150  # length of the LR schedule
    stop_epoch: int = None  # stop after this many epochs of the schedule (for training without val); None = all
    patience: int = 25  # early stopping on `select`; needs val frames
    freeze_bn: bool = False
    grad_clip: float = 1.0
    num_workers: int = 4
    loss: str = "dice_bce"
    threshold: float = 0.5
    seed: int = SEED
    # Graffiti on neighboring cars isn't labeled, so only the car plus this many pixels counts in the loss and scoring
    off_car_margin: int = 20
    select: str = "val_iou_pooled"  # metric for picking the best epoch and for early stopping (higher is better)
    # Model 3: a second output trained on the marking labels (logos, reporting marks), so markings become something the
    # model learns about instead of plain background. Graffiti stays output 0 and is the only output that's scored.
    # Frames without marking labels (supplemental, synthetic) give the marking output no loss.
    marking_head: bool = False
    aug: str = "base"  # augmentation preset from seg.GRAF_AUGS: "base" or "strong" (stronger colour/contrast changes)


@dataclass(frozen=True)
class CarConfig(_Config):
    """Model 1 (car segmentation)."""
    encoder: str = "resnet34"
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    epochs: int = 150
    stop_epoch: int = None
    patience: int = 25
    freeze_bn: bool = False
    threshold: float = 0.5
    grad_clip: float = 1.0
    num_workers: int = 4
    seed: int = SEED


# Settings that change how fast a run trains, not what it learns. They're ignored when a saved run is checked against
# an experiment's config.
RUNTIME_KEYS = {"num_workers", "val_batch_size"}
