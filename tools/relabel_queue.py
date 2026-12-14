#!/usr/bin/env python3
"""
Ranked relabel queue for Model 2: the train and val frames, scored against the CURRENT labels.

Writes build/model2-relabel-queue.csv (rerun after every label fix or retrain). One row per frame, train and val.
Frames are ranked by whole-object disagreement between the label and the model, not by edge slack:

    ls_task_id      the ID you see in Label Studio (161-499): use this to find the frame
    split           train / val
    rank            within split: biggest disagreeing object first, then lowest IoU
    frame           dataset file number (datasets/main/images/<frame>.png)
    ls_inner_id     Label Studio's internal counter (not shown in the UI)
    flag            "label ignored" = a labeled region the model (almost) entirely rejects;
                    "unlabeled find" = a region the model calls graffiti with (almost) no label under it.
                    Either means: open the frame and decide who is right. A wrong label is a relabel; a correct
                    label means a model miss (e.g. task 240's high GATX piece) or false alarm to note.
    missed_n, missed_pp   number and total size (pp of car area) of "label ignored" objects
    extra_n, extra_pp     number and total size of "unlabeled find" objects
    iou, label_cov, pred_cov, cov_err (pp, predicted - labeled)
    done            for you to tick off (kept when the queue is regenerated)

Only the target car (+ OFF_CAR_MARGIN px) is considered: graffiti on neighboring cars is never labeled.
An object is a connected region of at least OBJ_MIN_PX pixels; it counts as disagreeing when less than OBJ_MAX_OVERLAP
of it is covered by the other mask. Train frames flag less often because the model has seen their labels, so a
flag on a train frame is a strong hint.

Test is left out on purpose: test labels get a blind pass, not one guided by the model.

Usage:
    uv run tools/relabel_queue.py                    # latest graf_* run
    uv run tools/relabel_queue.py --run graf_r34_v2_s124
"""
import argparse, csv, json, sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graffiti import data, paths  # noqa: E402
from graffiti.contact import _predict_prob, OFF_CAR_MARGIN  # noqa: E402
from graffiti.data import care_region, load_mask  # noqa: E402

RUNS = paths.RUNS


def load_ids():
    return {s: (data.ls_task_id(s), data.ls_inner_id(s)) for s in (r["stem"] for r in data.splits())}


def predict_prob(model, img_bgr, mean, std, device):  # mean/std kept for the call sites below
    return _predict_prob(model, img_bgr, device)

OBJ_MIN_PX = 1000  # smallest region considered an object (~0.05-0.1 pp of a typical car)
OBJ_MAX_OVERLAP = 0.2  # a region is "ignored"/"unlabeled" when less than this share is covered by the other mask


def latest_run(prefix="graf_"):
    runs = [d for d in RUNS.glob(f"{prefix}*") if (d / "model.pt").exists() and (d / "config.json").exists()]
    return max(runs, key=lambda d: json.loads((d / "config.json").read_text())["saved_at"]).name


def disagreeing_objects(a, b, car):
    """Connected regions of `a` (>= OBJ_MIN_PX) with < OBJ_MAX_OVERLAP covered by `b`: (count, total pp of car)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
    n_car = max(int(car.sum()), 1)
    cnt, area = 0, 0
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < OBJ_MIN_PX:
            continue
        region = lab == k
        if b[region].mean() < OBJ_MAX_OVERLAP:
            cnt += 1
            area += int((region & car).sum())
    return cnt, round(100 * area / n_car, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="default: the most recently saved graf_* run")
    ap.add_argument("--threshold", type=float, default=None, help="default: the run's config threshold")
    ap.add_argument("--out", default="build/model2-relabel-queue.csv")
    args = ap.parse_args()

    run = args.run or latest_run()
    cfg = json.loads((RUNS / run / "config.json").read_text())["config"]
    thr = cfg.get("threshold", 0.5) if args.threshold is None else args.threshold
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet(cfg["encoder"], encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(torch.load(RUNS / run / "model.pt", map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    norm = smp.encoders.get_preprocessing_params(cfg["encoder"])
    mean, std = np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32)

    ids = load_ids()
    done = {}
    if Path(args.out).exists():  # keep ticks from the previous queue
        done = {r["ls_task_id"]: r["done"] for r in csv.DictReader(open(args.out)) if r.get("done", "").strip()}
    frames = [r for r in csv.DictReader(open(paths.MAIN / "splits.csv")) if r["split"] in ("train", "val")]
    scored = []
    for i, fr in enumerate(frames, 1):
        s, sp = fr["stem"], fr["split"]
        img = cv2.imread(str(data.image_path(s)))
        shape = img.shape[:2]
        g, car, mk = (load_mask(s, c, shape) for c in ("graffiti", "train_car", "marking"))
        care = care_region(car)
        p = (predict_prob(model, img, mean, std, device) > thr) & care
        g = g & care
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        n_car = max(int(car.sum()), 1)
        lc, pc = 100 * (g & car).sum() / n_car, 100 * (p & car).sum() / n_car
        task, inner = ids.get(s, (None, None))
        labeled = bool(g.any())
        mn, mpp = disagreeing_objects(g, p, car)  # labeled regions the model ignores
        xn, xpp = disagreeing_objects(p, g, car)  # predicted regions with no label
        flag = " + ".join(f for f, on in (("label ignored", mn), ("unlabeled find", xn)) if on)
        scored.append(dict(
            ls_task_id=task, split=sp, rank=None, frame=s, ls_inner_id=inner, flag=flag,
            missed_n=mn, missed_pp=mpp, extra_n=xn, extra_pp=xpp,
            iou=round(tp / (tp + fp + fn), 4) if labeled else "",
            label_cov=round(lc, 3), pred_cov=round(pc, 3), cov_err=round(pc - lc, 3),
            done=done.get(str(task), "")))
        if i % 50 == 0:
            print(f"  {i}/{len(frames)}", flush=True)

    out = []
    for sp in ("val", "train"):
        rows = [r for r in scored if r["split"] == sp]
        rows.sort(key=lambda r: (-max(r["missed_pp"], r["extra_pp"]), r["iou"] if r["iou"] != "" else 1.0))
        for k, r in enumerate(rows, 1):
            r["rank"] = k
        out += rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    print(f"{run} @ t={thr} -> {args.out} ({len(out)} frames)")
    for sp in ("val", "train"):
        fl = [x for x in out if x["split"] == sp and x["flag"]]
        print(f"\n== {sp}: {len(fl)} flagged frames, biggest disagreement first")
        for r in fl[:20]:
            iou_txt = "  -  " if r["iou"] == "" else f'{r["iou"]:.3f}'
            print(f'{r["rank"]:>3}  task {r["ls_task_id"]:>3}  (frame {r["frame"]})  {r["flag"]:<30}  '
                  f'ignored {r["missed_n"]} ({r["missed_pp"]:.2f} pp)  unlabeled {r["extra_n"]} ({r["extra_pp"]:.2f} pp)  '
                  f'IoU {iou_txt}  cov {r["label_cov"]:.2f} -> {r["pred_cov"]:.2f}')

if __name__ == "__main__":
    main()
