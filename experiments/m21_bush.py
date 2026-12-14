"""The baseline plus 14 extra autorack frames partly hidden by a bush (train only), v1 labels. Autoracks are the car
type the baseline struggles with most."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment(
    "graf_r34_m21bush", labels="v1", train=("main:train", "sup:bush"),
    description="Model 2 + the 'bush' supplemental batch (datasets/autorack-bush).",
)
