"""The baseline with a ResNet-50 encoder instead of ResNet-34, v2 labels. Same family, but deeper: does more encoder
capacity help with only 212 training frames? Compare with graffiti_v2.py (same labels, seeds and settings)."""
from graffiti.config import GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment(
    "graf_r50_v2", labels="v2", config=GraffitiConfig(encoder="resnet50"),
    description="Model 2 with a ResNet-50 encoder, v2 labels.",
)
