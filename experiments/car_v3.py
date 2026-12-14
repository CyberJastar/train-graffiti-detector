"""Model 1 (car) on the v3 labels, where 87 car masks (mostly hoppers) were redrawn after reviewing where the car
model disagreed with them. Same settings as car_v1.py. This is the final car model."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("car_r34_v3", model="car", labels="v3", description="Model 1, v3 labels.")
