"""The baseline with 768 px training crops instead of 512 px, v1 labels: does more context per crop help?"""
from graffiti.config import GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment(
    "graf_r34_crop768", labels="v1", config=GraffitiConfig(crop=(768, 768)),
    description="Model 2 with 768 px crops.",
)
