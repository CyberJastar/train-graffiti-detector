"""Scoring a Model 2 run: a dated snapshot of its val scores, with a contact sheet of its worst frames.

Each snapshot is written to runs/<run>/contact/<YYYYMMDD-HHMM>[_<tag>]/:
    contact_sheet.png   one row per frame, worst coverage error first: the whole frame plus a zoom on the errors
    per_frame.csv       every frame in the split: IDs, coverage, error and IoU
    summary.json        pooled IoU, mean IoU, coverage MAE and bias, threshold and which labels were used

Predicting every frame is slow, so `score_run(name)` reuses the newest snapshot made with the same labels and only
scores again when the labels have changed. Every Model 2 comparison is built on these scores.

In the overlay, green is correct graffiti, red is predicted but not labeled, blue is labeled but missed, yellow
outlines the markings and white outlines the car.
Coverage uses the labeled car mask, so it measures the graffiti model on its own. IoU and the overlay only count the
car plus OFF_CAR_MARGIN pixels, because graffiti on neighboring cars was never labeled.
"""
import csv
import json
import shutil
from datetime import datetime

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from . import paths
from .data import (label_name, IMG_MEAN, IMG_STD, care_region, current_labels, image_path, labels_fingerprint, labels_option, load_mask,
                   ls_inner_id, ls_task_id, stems)
from .viz import densest_error_window, overlay

# Matches GraffitiConfig.off_car_margin. It's fixed here so every run is scored on the same region and stays comparable.
OFF_CAR_MARGIN = 20


@torch.no_grad()
def _predict_prob(model, img_bgr, device):
    h, w = img_bgr.shape[:2]
    x = (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - IMG_MEAN) / IMG_STD
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
    x = F.pad(x, (0, -(-w // 32) * 32 - w, 0, -(-h // 32) * 32 - h))
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, 0, :h, :w].cpu().numpy()


@labels_option
def contact_sheet(run, split="val", n=12, threshold=None, compare=None, tag="", sheet=True, out_root=None):
    """Score `run` on `split`, write a snapshot folder and return its summary (with "dir" set to the folder).
    out_root: where the snapshot goes (default: runs/<run>/contact/).
    labels="v1" scores against that label version instead of the current one.
    compare: a previous per_frame.csv, whose errors are shown next to the new ones as "before"."""
    import matplotlib.pyplot as plt

    run_dir = paths.RUNS / run
    cfg = json.loads((run_dir / "config.json").read_text())["config"]
    thr = cfg.get("threshold", 0.5) if threshold is None else threshold
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(cfg["encoder"], encoder_weights=None, in_channels=3, classes=2 if cfg.get("marking_head") else 1)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    model = model.to(device).eval()

    split_stems = stems(split)
    before = {}
    if compare:
        before = {r["stem"]: r for r in csv.DictReader(open(compare))}

    rows, cache, tot = [], {}, np.zeros(3, np.int64)
    for s in split_stems:
        img = cv2.imread(str(image_path(s)))
        shape = img.shape[:2]
        g, car, mk = (load_mask(s, c, shape) for c in ("graffiti", "train_car", "marking"))
        care = care_region(car, OFF_CAR_MARGIN)
        p = (_predict_prob(model, img, device) > thr) & care
        g = g & care  # IoU counts the car plus the margin; coverage below still uses the exact car mask
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        tot += (tp, fp, fn)
        n_car = max(int(car.sum()), 1)
        gt_cov, pred_cov = 100 * (g & car).sum() / n_car, 100 * (p & car).sum() / n_car
        r = {"stem": s, "ls_task_id": ls_task_id(s), "ls_inner_id": ls_inner_id(s), "gt_cov": round(gt_cov, 3),
             "pred_cov": round(pred_cov, 3), "cov_err": round(pred_cov - gt_cov, 3),
             "iou": round(tp / (tp + fp + fn), 4) if tp + fp + fn else None, "tp": tp, "fp": fp, "fn": fn}
        if before:
            b = before.get(s, {})
            r["cov_err_before"] = round(float(b["cov_err"]), 3) if b.get("cov_err") not in (None, "") else None
            r["iou_before"] = round(float(b["iou"]), 4) if b.get("iou") not in (None, "", "nan") else None
        rows.append(r)
        if sheet:
            cache[s] = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), p, g, mk, car)

    rows.sort(key=lambda r: -abs(r["cov_err"]))
    tagged = [r for r in rows if r["tp"] + r["fn"] > 0]
    summary = {
        "run": run, "split": split, "n_frames": len(rows), "threshold": thr,
        "created": datetime.now().isoformat(timespec="seconds"),
        "labels": label_name(current_labels()),
        "labels_fingerprint": labels_fingerprint(split_stems),
        "pooled_iou": round(float(tot[0] / tot.sum()), 4),
        "mean_iou_frames_with_graffiti": round(float(np.mean([r["iou"] for r in tagged])), 4),
        "coverage_mae_pp": round(float(np.mean([abs(r["cov_err"]) for r in rows])), 3),
        "coverage_bias_pp": round(float(np.mean([r["cov_err"] for r in rows])), 3),
        "max_abs_cov_err_pp": round(abs(rows[0]["cov_err"]), 3),
        "compare": str(compare) if compare else None,
    }
    if before:
        errs_b = [abs(r["cov_err_before"]) for r in rows if r.get("cov_err_before") is not None]
        summary["coverage_mae_pp_before"] = round(float(np.mean(errs_b)), 3) if errs_b else None

    out = (out_root or run_dir / "contact") / (datetime.now().strftime("%Y%m%d-%H%M") + (f"_{tag}" if tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    if compare:
        shutil.copy2(compare, out / "compare_before.csv")  # keep what it was compared against with the snapshot
    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if sheet:
        n = min(n, len(rows))
        fig, axes = plt.subplots(n, 2, figsize=(20, 3.4 * n + 1.2), gridspec_kw={"width_ratios": [3, 1]}, squeeze=False)
        head = (f"{run}  |  {split}, {len(rows)} frames, t = {thr}  |  labels {summary['labels_fingerprint']}  |  "
                f"{summary['created'][:16].replace('T', ' ')}\n"
                f"pooled IoU {summary['pooled_iou']:.4f}   mean IoU (frames with graffiti) {summary['mean_iou_frames_with_graffiti']:.4f}   "
                f"coverage MAE {summary['coverage_mae_pp']:.2f} pp   bias {summary['coverage_bias_pp']:+.2f} pp"
                + (f"   (MAE before: {summary['coverage_mae_pp_before']:.2f} pp)" if summary.get("coverage_mae_pp_before") is not None else "")
                + "\ngreen = correct   red = predicted, not labeled   blue = labeled, missed   yellow = marking   white = car outline")
        fig.suptitle(head, fontsize=12, x=0.01, ha="left", y=1 - 0.15 / (3.4 * n + 1.2))
        for rank, ((a, z), r) in enumerate(zip(axes, rows[:n]), 1):
            img, p, g, mk, car = cache[r["stem"]]
            ov = overlay(img, p, g, mk, car)
            y0, y1, x0, x1 = densest_error_window(p, g)
            full = ov.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (255, 0, 255), 4)
            a.imshow(full); a.axis("off"); z.imshow(ov[y0:y1, x0:x1], interpolation="nearest"); z.axis("off")
            iou = "n/a (clean)" if r["iou"] is None else f"{r['iou']:.3f}"
            was = ""
            if r.get("cov_err_before") is not None:
                was = f"  (before: {r['cov_err_before']:+.2f} pp" + (f", IoU {r['iou_before']:.3f})" if r.get("iou_before") is not None else ")")
            a.set_title(f"#{rank}  frame {r['stem']} | LS task {r['ls_task_id']} | inner {r['ls_inner_id']}   —   coverage "
                        f"{r['gt_cov']:.2f}% labeled → {r['pred_cov']:.2f}% predicted ({r['cov_err']:+.2f} pp)   IoU {iou}{was}",
                        loc="left", fontsize=11)
            z.set_title("zoom: densest errors (magenta box)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 1 - 1.0 / (3.4 * n + 1.2)))
        fig.savefig(out / "contact_sheet.png", dpi=110)
        plt.close(fig)
    print(f"{run}: pooled IoU {summary['pooled_iou']:.4f}, coverage MAE {summary['coverage_mae_pp']:.3f} pp -> {out}")
    return {**summary, "dir": out}


def current_snapshot(name, fp, split="val"):
    """The newest snapshot of `name` scored on `split` with the labels fingerprinted as `fp`, or None."""
    for d in sorted((paths.RUNS / name / "contact").glob("*"), reverse=True):  # names start with the date, so newest first
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            if s.get("split") == split and s.get("labels_fingerprint") == fp:
                return {**s, "dir": d}


@labels_option
def score_run(name, tag="improve", n=16, split="val"):
    """A run's val scores (its snapshot's summary.json, with "dir"), against the current labels unless labels= says
    otherwise. Reuses a snapshot made with the same labels if there is one, and scores the run if not."""
    fp = labels_fingerprint(stems(split))
    snap = current_snapshot(name, fp, split)
    if snap is None:
        if not (paths.RUNS / name / "model.pt").exists():
            raise FileNotFoundError(f"runs/{name}: no snapshot for the current labels and no model.pt to score")
        v = current_labels()
        snap = contact_sheet(name, split=split, n=n, tag=tag + (f"_labels{v}" if v else ""))
    return snap


def per_frame(snapshot):
    """A snapshot's per-frame scores, keyed by Label Studio task ID."""
    return {int(r["ls_task_id"]): r for r in csv.DictReader(open(snapshot["dir"] / "per_frame.csv"))}
