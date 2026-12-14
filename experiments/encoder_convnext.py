"""The baseline with a ConvNeXt-Tiny encoder (timm, pretrained on ImageNet-12k and fine-tuned on 1k) instead of
ResNet-34, v2 labels: a more modern encoder of about ResNet-50's size. Compare with graffiti_v2.py.
ConvNeXt uses LayerNorm rather than BatchNorm, so freeze_bn would do nothing here (the baseline leaves it off
anyway)."""
from graffiti.config import GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment(
    "graf_cnxt_v2", labels="v2", config=GraffitiConfig(encoder="tu-convnext_tiny"),
    description="Model 2 with a ConvNeXt-Tiny encoder, v2 labels.",
)
