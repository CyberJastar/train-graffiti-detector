"""Stronger augmentation with a 1.5x longer schedule (225 epochs, patience 25), since stronger augmentation often
needs more epochs to pay off. Otherwise the same as sweep/aug_strong."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2_augs_e225", labels="v2", config=GraffitiConfig(aug="strong", epochs=225),
                        seeds=SWEEP_SEEDS,
                        description="Model 2, v2 labels: strong augmentation, 225-epoch schedule, patience 25, 5 seeds.")
