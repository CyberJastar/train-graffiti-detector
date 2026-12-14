"""The threshold-choosing helpers in graffiti.analysis (threshold_*), on made-up frames: no data or weights needed."""
import numpy as np
import pandas as pd
import pytest

from graffiti import analysis
from graffiti.seg import graffiti_frame_stats


def _frame(seed, h=60, w=80):
    rng = np.random.default_rng(seed)
    car = np.zeros((h, w), bool); car[10:50, 5:75] = True
    care = np.zeros((h, w), bool); care[5:55, 0:80] = True
    g = car & (rng.random((h, w)) < 0.3)
    prob = np.clip(np.where(g, 0.65, 0.35) + rng.normal(0, 0.2, (h, w)), 0, 1).astype(np.float16)
    prob[0, 0] = np.float16(0.5)  # a pixel exactly at a threshold: prob > t is strict
    return prob, {"graffiti": g, "train_car": car, "marking": rng.random((h, w)) < 0.1, "care": care}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_frame_stats_all_t_matches_per_threshold(seed):
    prob, gt = _frame(seed)
    for st in analysis.frame_stats_all_t(prob, gt):
        ref = graffiti_frame_stats(prob.astype(np.float32), gt, st["t"])
        for k, v in ref.items():
            assert st[k] == pytest.approx(v), (st["t"], k)


def _frames(best_t, gain, runs=5, n=40, noise=0.02, seed=0):
    """Synthetic long table: |coverage error| per frame is lowest at best_t, `gain` pp lower than at 0.5."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(runs):
        for f in range(n):
            for t in analysis.SWEEP_THRESHOLDS:
                err = 0.7 + 4 * (t - best_t) ** 2 + rng.normal(0, noise)
                rows.append({"run": f"r{r}", "stem": f"s{f}", "ls_task_id": f, "t": t, "tp": 90, "fp": 5, "fn": 5,
                             "gt_cov": 5.0, "pred_cov": 5.0 + err, "cov_err": err, "marking_px": 0, "marking_fp_px": 0})
    df = pd.DataFrame(rows)
    if gain is not None:  # rescale so MAE(0.5) - MAE(best_t) == gain
        d = 4 * (0.5 - best_t) ** 2
        if d:
            df["cov_err"] = 0.7 + (df.cov_err - 0.7) * gain / d
    return df


def test_curves_pooled_iou():
    c = analysis.threshold_curves(_frames(0.5, None))
    assert c.loc[0.5, "pooled_iou"] == pytest.approx(90 / 100)  # tp / (tp + fp + fn), pooled over frames


def test_decision_moves_only_with_replication():
    f = _frames(0.65, 0.2)
    t, checks, per_run = analysis.threshold_decision(f, replicate=_frames(0.65, 0.2, seed=1))
    assert t == 0.65 and checks.loc["t* (lowest mean coverage MAE)", "value"] == 0.65
    assert (per_run["own best t"] == 0.65).all()
    t, checks, _ = analysis.threshold_decision(f)  # no replication: stay
    assert t == 0.5 and not checks.loc["replication", "pass"]


def test_decision_stays_on_small_or_unreplicated_gain():
    t, checks, _ = analysis.threshold_decision(_frames(0.65, 0.01), replicate=_frames(0.65, 0.01, seed=1))
    assert t == 0.5 and not checks.loc["mean gain ≥ 0.05 pp", "pass"]
    t, _, _ = analysis.threshold_decision(_frames(0.65, 0.2), replicate=_frames(0.35, 0.2, seed=1))
    assert t == 0.5  # the other GPU's runs are worse at 0.65 than at 0.5


def test_decision_flat_stays_at_base():
    t, checks, _ = analysis.threshold_decision(_frames(0.5, None), replicate=_frames(0.5, None, seed=1))
    assert t == 0.5 and checks.loc["t* (lowest mean coverage MAE)", "value"] == 0.5
