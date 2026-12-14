"""Model 2 (graffiti) on the v2 labels, where frames 204 and 029 were refilled to follow the "fill letter-sized gaps,
leave word-sized gaps" rule. Same config as graffiti_v1.py. The v3 labels only changed car masks, so the graffiti masks
are the same in v2 and v3."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("graf_r34_v2", labels="v2", description="Model 2 baseline config, v2 labels.")
