"""Measure how much of a rail car is covered in graffiti.

Model 1 segments the car (C), Model 2 segments the graffiti (G), and coverage is |G ∩ C| / |C|.

A quick example (main.ipynb walks through everything):
    from graffiti import experiments
    exp = experiments.load("graffiti_v1")[0]
    experiments.train(exp)
    scores = experiments.score(exp)
"""
