"""Learning curve (research question 1): would more labeled data help? Trains on nested 25 / 50 / 75% subsets of
the train split (fixed shuffle, seed 0), v1 labels. The 100% point is graffiti_v1.py."""
from graffiti.experiments import Experiment

EXPERIMENTS = [
    Experiment("graf_r34_lc25", labels="v1", train=("main:train@0.25",), description="25% of train (53 frames)"),
    Experiment("graf_r34_lc50", labels="v1", train=("main:train@0.5",), description="50% of train (106 frames)"),
    Experiment("graf_r34_lc75", labels="v1", train=("main:train@0.75",), description="75% of train (159 frames)"),
]
