"""Model 2 (graffiti) on the v1 labels with the GraffitiConfig defaults: the baseline that every Model 2 experiment on
the v1 labels is compared against."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v1", labels="v1",
                        description="Model 2 baseline: U-Net ResNet-34 on 512 px crops, graffiti only, v1 labels.")
