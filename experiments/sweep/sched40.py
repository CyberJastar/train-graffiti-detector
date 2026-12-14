"""Learning-rate schedule: the cosine schedule runs over 40 epochs instead of 150, with early stopping off
(patience=0), so every run decays all the way to 1% of the peak LR. The best epoch on val is still the one kept.
Compare with sweep/base5."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2_e40", labels="v2", config=GraffitiConfig(epochs=40, patience=0), seeds=SWEEP_SEEDS,
                        description="Model 2, v2 labels: 40-epoch schedule, no early stopping.")
