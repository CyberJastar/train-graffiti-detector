"""The baseline for the tuning sweeps: graffiti_v2 at 5 seeds. It has the same run names as graffiti_v2, so the
3 runs already trained (seeds 124, 128, 171) are reused and only seeds 79 and 88 are trained. It lives in
experiments/sweep/ so retrain_all doesn't list those runs twice."""
from graffiti.config import SWEEP_SEEDS
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2", labels="v2", seeds=SWEEP_SEEDS,
                        description="Model 2 baseline config, v2 labels, 5 seeds (tuning sweeps).")
