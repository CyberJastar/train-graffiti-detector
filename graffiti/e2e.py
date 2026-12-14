"""End-to-end evaluation: coverage with both masks predicted, how much error each model contributes, and how much a
car boundary that's a few pixels off costs."""
import time

import cv2
import numpy as np
import pandas as pd
import torch

from . import data
from .config import DEVICE
from .metrics import area_error_pct, boundary, bootstrap_ci, coverage_pct

# Every way to compute coverage, as (car mask, graffiti mask), each either labeled ("GT") or predicted
COMBOS = [("GT", "GT"), ("predicted", "GT"), ("GT", "predicted"), ("predicted", "predicted")]
SHIFTS_PX = [-10, -6, -3, -1, 0, 1, 3, 6, 10]  # how far to move the car outline; negative shrinks it


def predict_coverage(image, car_model, graf_model, car_t=0.5, graf_t=0.5):
    """Run both models on one RGB frame. Returns the car and graffiti masks and the coverage, |G ∩ C| / |C|."""
    from .car import predict_car_prob
    from .seg import predict_graffiti_prob
    car = predict_car_prob(car_model, image) > car_t
    graf = predict_graffiti_prob(graf_model, image)[0] > graf_t
    return {"car": car, "graffiti": graf, "coverage_pct": coverage_pct(graf, car)}


@data.labels_option
def predict_split(car_run, graf_runs, split="val", car_t=0.5, graf_t=0.5):
    """Predict every frame of `split` once, with the car model and each graffiti run, and keep the labeled masks next
    to the predictions: {stem: {gt_car, gt_graf, car, graf: {run: mask}}}. The other functions here reuse the result."""
    from .car import load_car_model, predict_car_prob
    from .seg import load_graffiti_model, predict_graffiti_prob
    stems_ = data.stems(split)
    t0 = time.time()
    imgs = {s: data.load_image(s) for s in stems_}
    out = {}
    car_model = load_car_model(car_run)
    for s in stems_:
        gt = data.load_masks(s, ["graffiti", "train_car"], shape=imgs[s].shape[:2])
        out[s] = {"gt_car": gt["train_car"], "gt_graf": gt["graffiti"],
                  "car": predict_car_prob(car_model, imgs[s]) > car_t, "graf": {}}
    del car_model
    for run in graf_runs:
        m = load_graffiti_model(run)
        for s in stems_:
            out[s]["graf"][run] = predict_graffiti_prob(m, imgs[s])[0] > graf_t
        del m
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    if data.current_labels() is None:  # catch masks that are out of date with splits.csv (built from the current labels)
        ref = {r["stem"]: r["coverage_pct"] for r in data.splits()}
        dev = max(abs(coverage_pct(out[s]["gt_graf"], out[s]["gt_car"]) - ref[s]) for s in stems_)
        assert dev < 0.01, "splits.csv coverage is stale: run `python -m graffiti prepare`"
    print(f"labels {data.current_labels() or 'current'} | predicted {len(stems_)} {split} frames with {car_run} + {len(graf_runs)} Model 2 run(s) in {time.time() - t0:.0f}s")
    return out


def e2e_rows(preds, run):
    """One row per frame: labeled and predicted coverage, the error, and the car model's area error."""
    rows = []
    for s, p in preds.items():
        gt_cov, pred_cov = coverage_pct(p["gt_graf"], p["gt_car"]), coverage_pct(p["graf"][run], p["car"])
        rows.append({"stem": s, "ls_task_id": data.ls_task_id(s), "gt_cov": gt_cov, "pred_cov": pred_cov,
                     "cov_err": pred_cov - gt_cov, "car_area_err_pct": area_error_pct(p["car"], p["gt_car"])})
    return pd.DataFrame(rows).set_index("stem")


def e2e_summary(preds, runs):
    """One row per graffiti run: end-to-end coverage MAE with its 95% CI, bias, RMSE and the worst frame."""
    rows = []
    for run in runs:
        err = e2e_rows(preds, run).cov_err.to_numpy()
        m, lo, hi = bootstrap_ci(np.abs(err))
        rows.append({"Model 2 run": run, "MAE pp": m, "95% CI": f"{lo:.3f}–{hi:.3f}", "bias pp": err.mean(),
                     "RMSE pp": np.sqrt((err ** 2).mean()), "worst pp": np.abs(err).max(),
                     "within ±0.5/±1/±2 pp": "/".join(str(int((np.abs(err) <= t).sum())) for t in (0.5, 1, 2))})
    return pd.DataFrame(rows).set_index("Model 2 run")


def combo_errors(preds, run, car_src, graf_src):
    """Per-frame coverage error (pp) when the car and graffiti masks come from the given sources."""
    out = []
    for p in preds.values():
        car = p["gt_car"] if car_src == "GT" else p["car"]
        graf = p["gt_graf"] if graf_src == "GT" else p["graf"][run]
        out.append(coverage_pct(graf, car) - coverage_pct(p["gt_graf"], p["gt_car"]))
    return np.array(out)


def error_propagation(preds, runs):
    """Per-frame errors for every combination of labeled and predicted masks: {run: {(car, graffiti): errors}}.
    Comparing them shows how much of the end-to-end error comes from each model."""
    return {run: {c: combo_errors(preds, run, *c) for c in COMBOS} for run in runs}


def propagation_table(prop, main):
    """Coverage error for each mask combination: the main run in detail, plus the MAE as mean ± sd over all runs."""
    rows = []
    for c in COMBOS:
        e = prop[main][c]
        m, lo, hi = bootstrap_ci(np.abs(e))
        seeds = np.array([np.abs(prop[r][c]).mean() for r in prop])
        rows.append({"car": c[0], "graffiti": c[1], "MAE pp": m, "95% CI": f"{lo:.3f}–{hi:.3f}", "bias pp": e.mean(),
                     "RMSE pp": np.sqrt((e ** 2).mean()),
                     f"MAE, {len(seeds)} runs": f"{seeds.mean():.3f}" + (f" ± {seeds.std(ddof=1):.3f}" if len(seeds) > 1 else "")})
    return pd.DataFrame(rows).set_index(["car", "graffiti"])


def additivity(prop, main):
    """Do the car-only and graffiti-only errors simply add up to the end-to-end error, or do they interact?"""
    car_e, graf_e, e2e_e = (prop[main][c] for c in (("predicted", "GT"), ("GT", "predicted"), ("predicted", "predicted")))
    inter = e2e_e - (car_e + graf_e)
    return {"mean |e2e − (car + graffiti)| pp": np.abs(inter).mean(), "max pp": np.abs(inter).max(),
            "corr(car err, graffiti err)": np.corrcoef(car_e, graf_e)[0, 1],
            "variance share: car": car_e.var() / e2e_e.var(), "variance share: graffiti": graf_e.var() / e2e_e.var()}


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def shift_mask(mask, k):
    """Grow (k > 0) or shrink (k < 0) a mask's outline by k pixels."""
    if k == 0:
        return mask
    op = cv2.dilate if k > 0 else cv2.erode
    return op(mask.astype(np.uint8), _disk(abs(k))).astype(bool)


def boundary_sensitivity(preds, shifts=SHIFTS_PX):
    """How much a sloppy car boundary costs. Returns two arrays:
    shift   (frames × shifts) the change in coverage (pp) when the labeled car outline moves by k pixels
    offset  (frames) the car model's error expressed as a boundary offset in pixels: area difference / perimeter"""
    shift = np.array([[coverage_pct(p["gt_graf"], shift_mask(p["gt_car"], k)) - coverage_pct(p["gt_graf"], p["gt_car"])
                       for k in shifts] for p in preds.values()])
    offset = np.array([(p["car"].sum() - p["gt_car"].sum()) / max(boundary(p["gt_car"]).sum(), 1) for p in preds.values()])
    return shift, offset


def sensitivity_table(shift, shifts=SHIFTS_PX):
    """Summarize boundary_sensitivity's shifts: one row per offset."""
    return pd.DataFrame({"k px": shifts, "mean shift pp": shift.mean(0), "mean |shift| pp": np.abs(shift).mean(0),
                         "max |shift| pp": np.abs(shift).max(0)}).set_index("k px")
