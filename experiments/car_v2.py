"""Model 1 (car) on the v2 labels, where 55 car masks were cleaned (mostly hoppers, with the bottom edge now
including a flush underframe pipe). Same settings as car_v1.py."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("car_r34_v2", model="car", labels="v2", description="Model 1, v2 labels.")
