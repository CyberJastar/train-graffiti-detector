"""Model 1 (car) on the v1 labels: a U-Net with a ResNet-34 encoder on whole frames, with the CarConfig defaults.
car_v2.py and car_v3.py train the same model on the v2 and v3 labels, to see whether cleaner car labels make a better
car model. `python -m graffiti car-compare car_v1 car_v2 car_v3` compares the three."""
from graffiti.experiments import Experiment

EXPERIMENT = Experiment("car_r34_v1", model="car", labels="v1",
                        description="Model 1: U-Net ResNet-34 on whole frames, v1 labels.")
