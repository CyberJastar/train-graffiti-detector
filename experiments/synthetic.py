"""The baseline plus 106 copy-paste synthetic frames (a third of the training set), v1 labels: more graffiti examples
without more labeling. The run name includes SYN_ID, a hash of the synthetic settings, so changing them gives new
runs."""
from graffiti.experiments import Experiment
from graffiti.synthetic import SYN_ID

EXPERIMENT = Experiment(
    f"graf_r34_syn{SYN_ID}", labels="v1", train=("main:train", "syn"),
    description="Model 2 + synthetic copy-paste frames (graffiti.synthetic.SYN_CFG).",
)
