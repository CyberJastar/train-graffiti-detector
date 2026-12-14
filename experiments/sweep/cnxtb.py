"""A much larger encoder: ConvNeXt-Base (timm convnext_base.fb_in22k_ft_in1k, pretrained on ImageNet-22k, about 88M
parameters against ResNet-34's 21M) in the same U-Net, with the baseline config and LR (3e-4). This is the final
graffiti model. Compare with sweep/base5; sweep/cnxtb_lr1e4 is the same at LR 1e-4.
history.csv records peak GPU memory (peak_mem_gb) and time per epoch (epoch_s), since these runs are much heavier."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_cnxtb_v2", labels="v2", config=GraffitiConfig(encoder="tu-convnext_base"),
                        seeds=SWEEP_SEEDS,
                        description="Model 2 with a ConvNeXt-Base encoder, baseline LR 3e-4, v2 labels, 5 seeds.")
