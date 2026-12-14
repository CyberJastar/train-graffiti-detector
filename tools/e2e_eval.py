#!/usr/bin/env python3
"""
End-to-end evaluation of the full pipeline: Model 1 predicts the car, Model 2 predicts the graffiti, and coverage
is |G_pred ∩ C_pred| / |C_pred|, compared with the labeled |G_GT ∩ C_GT| / |C_GT|. No ground truth is used at
inference time. Model 2 is the average probability of the given runs (a seed ensemble, without flipping).

For reference, it also scores Model 2 the way it was tuned ("isolated": with the labeled car mask, on the car plus a
20 px margin), so the gap between the two shows how much error Model 1 adds.

Per split it writes results/<out>/:
    <split>_per_frame.csv   per car: labeled / predicted coverage (e2e and isolated), errors, graffiti IoU, car IoU
    summary.json            every number in report.md
    report.md               one table per split

Usage (from the repo root, ideally on a GPU):
    uv run tools/e2e_eval.py --car car_r34_v3_s124 \
        --graf graf_cnxtb_v2_s124 graf_cnxtb_v2_s128 graf_cnxtb_v2_s171 graf_cnxtb_v2_s79 graf_cnxtb_v2_s88 \
        --splits val test --labels v3 --out e2e_final
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graffiti import data, paths  # noqa: E402
from graffiti.car import load_car_model, predict_car_prob  # noqa: E402
from graffiti.config import DEVICE  # noqa: E402
from graffiti.metrics import area_error_pct, bootstrap_ci, coverage_pct, iou  # noqa: E402
from graffiti.seg import load_graffiti_model, predict_graffiti_prob  # noqa: E402

MARGIN = 20  # matches GraffitiConfig.off_car_margin, so "isolated" scores the same region Model 2 was tuned on


def counts(p, g):
    return int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())


def score_split(split, car_model, graf_models, car_t, graf_t):
    rows = []
    for s in data.stems(split):
        img = data.load_image(s)
        gt = data.load_masks(s, ["graffiti", "train_car"], shape=img.shape[:2])
        g_gt, c_gt = gt["graffiti"], gt["train_car"]
        c_pred = predict_car_prob(car_model, img) > car_t
        prob = np.mean([predict_graffiti_prob(m, img)[0] for m in graf_models], 0)
        g_pred = prob > graf_t

        gt_cov = coverage_pct(g_gt, c_gt)
        e2e_cov = coverage_pct(g_pred, c_pred)  # both masks predicted
        iso_cov = coverage_pct(g_pred, c_gt)  # Model 2 alone (labeled car), as in tuning

        # Graffiti IoU end to end: graffiti on the predicted car vs graffiti on the labeled car
        e_tp, e_fp, e_fn = counts(g_pred & c_pred, g_gt & c_gt)
        # Graffiti IoU isolated: labeled car + margin, the Model 2 scoring region
        care = data.care_region(c_gt, MARGIN)
        i_tp, i_fp, i_fn = counts(g_pred & care, g_gt & care)

        rows.append({"stem": s, "ls_task_id": data.ls_task_id(s), "gt_cov": gt_cov,
                     "e2e_cov": e2e_cov, "e2e_err": e2e_cov - gt_cov,
                     "iso_cov": iso_cov, "iso_err": iso_cov - gt_cov,
                     "e2e_tp": e_tp, "e2e_fp": e_fp, "e2e_fn": e_fn,
                     "e2e_iou": e_tp / (e_tp + e_fp + e_fn) if e_tp + e_fp + e_fn else np.nan,
                     "iso_tp": i_tp, "iso_fp": i_fp, "iso_fn": i_fn,
                     "iso_iou": i_tp / (i_tp + i_fp + i_fn) if i_tp + i_fp + i_fn else np.nan,
                     "car_iou": iou(c_pred, c_gt), "car_area_err_pct": area_error_pct(c_pred, c_gt)})
    return pd.DataFrame(rows)


def summarize(df):
    out = {"n_frames": len(df), "n_with_graffiti": int((df.gt_cov > 0).sum()), "mean_gt_cov_pct": df.gt_cov.mean()}
    for k in ("e2e", "iso"):
        err = df[f"{k}_err"].to_numpy()
        m, lo, hi = bootstrap_ci(np.abs(err))
        tp, fp, fn = (df[f"{k}_{c}"].sum() for c in ("tp", "fp", "fn"))
        out[k] = {"cov_mae_pp": m, "cov_mae_ci95": [lo, hi], "cov_bias_pp": err.mean(),
                  "cov_rmse_pp": float(np.sqrt((err ** 2).mean())), "cov_median_abs_pp": float(np.median(np.abs(err))),
                  "cov_worst_pp": float(np.abs(err).max()),
                  "within_0.5_1_2_pp": [int((np.abs(err) <= t).sum()) for t in (0.5, 1, 2)],
                  "graffiti_iou_pooled": tp / max(tp + fp + fn, 1),
                  "graffiti_iou_mean_frames_with_graffiti": float(np.nanmean(df.loc[df.gt_cov > 0, f"{k}_iou"]))}
    out["car"] = {"iou_mean": df.car_iou.mean(), "abs_area_err_pct_mean": df.car_area_err_pct.abs().mean(),
                  "area_err_pct_bias": df.car_area_err_pct.mean(), "abs_area_err_pct_worst": df.car_area_err_pct.abs().max()}
    return out


def report_table(split, sm):
    e, i, c = sm["e2e"], sm["iso"], sm["car"]
    f = lambda v: f"{v:.3f}"
    lines = [f"## {split} ({sm['n_frames']} cars, {sm['n_with_graffiti']} with graffiti, mean labeled coverage "
             f"{sm['mean_gt_cov_pct']:.1f}%)", "",
             "| metric | end to end (both predicted) | Model 2 alone (labeled car) |", "|---|---|---|",
             f"| coverage MAE pp (95% CI) | **{f(e['cov_mae_pp'])}** ({f(e['cov_mae_ci95'][0])}–{f(e['cov_mae_ci95'][1])}) "
             f"| {f(i['cov_mae_pp'])} ({f(i['cov_mae_ci95'][0])}–{f(i['cov_mae_ci95'][1])}) |",
             f"| coverage bias pp | {e['cov_bias_pp']:+.3f} | {i['cov_bias_pp']:+.3f} |",
             f"| coverage RMSE pp | {f(e['cov_rmse_pp'])} | {f(i['cov_rmse_pp'])} |",
             f"| median \\|error\\| pp | {f(e['cov_median_abs_pp'])} | {f(i['cov_median_abs_pp'])} |",
             f"| worst \\|error\\| pp | {e['cov_worst_pp']:.2f} | {i['cov_worst_pp']:.2f} |",
             f"| cars within ±0.5 / ±1 / ±2 pp | {'/'.join(map(str, e['within_0.5_1_2_pp']))} "
             f"| {'/'.join(map(str, i['within_0.5_1_2_pp']))} |",
             f"| graffiti IoU, pooled | **{e['graffiti_iou_pooled']:.4f}** | {i['graffiti_iou_pooled']:.4f} |",
             f"| graffiti IoU, mean over cars with graffiti | {e['graffiti_iou_mean_frames_with_graffiti']:.4f} "
             f"| {i['graffiti_iou_mean_frames_with_graffiti']:.4f} |", "",
             f"Model 1 alone: car IoU {c['iou_mean']:.4f}, mean |car-area error| {c['abs_area_err_pct_mean']:.2f}% "
             f"(bias {c['area_err_pct_bias']:+.2f}%, worst {c['abs_area_err_pct_worst']:.2f}%).", ""]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car", required=True, help="Model 1 run")
    ap.add_argument("--graf", nargs="+", required=True, help="Model 2 run(s); several = mean-probability ensemble")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--labels", default="v3", help="label version scored against (default v3)")
    ap.add_argument("--car-t", type=float, default=0.5)
    ap.add_argument("--graf-t", type=float, default=0.5)
    ap.add_argument("--out", default="e2e_final", help="folder under results/")
    a = ap.parse_args()

    out = paths.ROOT / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    car_model = load_car_model(a.car)
    graf_models = [load_graffiti_model(r) for r in a.graf]
    env = {"device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE, "torch": torch.__version__}
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "car_run": a.car, "graffiti_runs": a.graf,
               "labels": a.labels, "car_t": a.car_t, "graf_t": a.graf_t, "env": env, "splits": {}}
    md = [f"# End-to-end evaluation: {a.car} + {len(a.graf)}-model Model 2 ensemble", "",
          f"Model 1 `{a.car}`; Model 2 mean probability of {', '.join(f'`{r}`' for r in a.graf)}. Thresholds "
          f"{a.car_t} / {a.graf_t}. Scored against the {a.labels} labels. {env['device']}, torch {env['torch']}, "
          f"{summary['created'][:16].replace('T', ' ')}.", "",
          "End to end: coverage = |G_pred ∩ C_pred| / |C_pred|; graffiti IoU = (G_pred ∩ C_pred) vs (G_GT ∩ C_GT). "
          "Model 2 alone: the labeled car mask, graffiti scored on the car + 20 px (how Model 2 was tuned). "
          "95% CI: bootstrap over cars.", ""]
    with torch.no_grad(), data.use_labels(a.labels):
        for split in a.splits:
            df = score_split(split, car_model, graf_models, a.car_t, a.graf_t)
            df.to_csv(out / f"{split}_per_frame.csv", index=False)
            sm = summarize(df)
            summary["splits"][split] = sm
            md += report_table(split, sm)
            e = sm["e2e"]
            print(f"{split}: e2e coverage MAE {e['cov_mae_pp']:.3f} pp (95% CI {e['cov_mae_ci95'][0]:.3f}–"
                  f"{e['cov_mae_ci95'][1]:.3f}), graffiti IoU {e['graffiti_iou_pooled']:.4f} | "
                  f"Model 2 alone MAE {sm['iso']['cov_mae_pp']:.3f} pp, IoU {sm['iso']['graffiti_iou_pooled']:.4f}", flush=True)
    summary["minutes"] = (time.time() - t0) / 60
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    (out / "report.md").write_text("\n".join(md))
    print(f"done in {summary['minutes']:.1f} min -> {out}/")


if __name__ == "__main__":
    main()
