"""The baseline plus only 7 of the additional frames: the ones that look most like val frame 018 (task 180), which
has outline-only pieces on a blue gondola. Ranked by eye at full resolution: 0429, 0500 and 0032 (outline pieces
filled with the car's colour, so most of the labeled area is bare car), then 0056 and 0460 (outline, line art and
lettering), then 0696 and 0752. Compare with sweep/base5 on the same GPU, with sweep/add_frames (all 33) as the other
reference."""
from graffiti.config import SWEEP_SEEDS
from graffiti.experiments import Experiment

FRAMES_018 = ("0032", "0056", "0429", "0460", "0500", "0696", "0752")

EXPERIMENT = Experiment("graf_r34_v2_add7", labels="v2", train=("main:train", "sup:add:" + ",".join(FRAMES_018)),
                        seeds=SWEEP_SEEDS,
                        description="Model 2 baseline config, v2 labels, + the 7 additional frames picked for frame 018, 5 seeds.")
