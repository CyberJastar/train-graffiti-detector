"""Model 3: the baseline with a second output trained on the marking labels (GraffitiConfig.marking_head), so logos
and reporting marks become something the model learns about instead of plain background. Graffiti is still output 0
and the only output that's scored, so the runs compare directly with sweep/base5 (same GPU, 5 seeds).
It trains on the main train frames only, since every one of them has its markings labeled. Watch the logo frames
(compare --logos) and how many marking pixels get called graffiti."""
from graffiti.config import SWEEP_SEEDS, GraffitiConfig
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2_m3", labels="v2", config=GraffitiConfig(marking_head=True), seeds=SWEEP_SEEDS,
                        description="Model 3: baseline config + a marking output, v2 labels, 5 seeds.")
