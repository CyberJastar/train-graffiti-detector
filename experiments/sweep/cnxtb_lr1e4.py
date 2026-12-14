"""The same as sweep/cnxtb (ConvNeXt-Base encoder) but at LR 1e-4, since large pretrained encoders often do better with
a lower learning rate than ResNet-34's 3e-4. Same seeds as sweep/cnxtb, so the two differ only in the LR."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_cnxtb_v2_lr1e4", labels="v2", config=GraffitiConfig(encoder="tu-convnext_base", lr=1e-4),
                        seeds=SWEEP_SEEDS,
                        description="Model 2 with a ConvNeXt-Base encoder, LR 1e-4, v2 labels, 5 seeds.")
