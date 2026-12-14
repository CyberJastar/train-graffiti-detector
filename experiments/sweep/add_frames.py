"""The baseline plus 33 additional frames (datasets/additional-frames, source "sup:add") in train only. They come
from a second recording session on a different day and were picked for the model's blind spots: dark cars with white
or faint tags, faint tags on rust, logos next to graffiti, and outline pieces filled with the car's colour.
Compare with sweep/base5 on the same GPU, and look at the hardest frames, not just the overall numbers."""
from graffiti.config import SWEEP_SEEDS
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2_add", labels="v2", train=("main:train", "sup:add"), seeds=SWEEP_SEEDS,
                        description="Model 2 baseline config, v2 labels, + 33 additional frames (sup:add), 5 seeds.")
