"""Stronger augmentation: bigger colour and contrast changes (seg.graf_aug_strong: colour jitter ±0.3, gamma,
contrast reduction, CLAHE, noise and JPEG artifacts), aimed at faint tags and low-contrast autoracks. Baseline schedule.
Compare with sweep/base5 on the same GPU, seed against seed and 5-model ensemble against ensemble."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2_augs", labels="v2", config=GraffitiConfig(aug="strong"), seeds=SWEEP_SEEDS,
                        description="Model 2, v2 labels: strong photometric augmentation, baseline schedule, 5 seeds.")
