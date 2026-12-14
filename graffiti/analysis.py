"""The analyses behind the notebook: dataset checks, evaluating each model on val, the worst frames, inspecting one
frame by its Label Studio task ID, choosing the graffiti threshold, and seed ensembles.

These functions return data (dicts and DataFrames). The matching figures are in graffiti.plots.
"""
import time

import cv2
import numpy as np
import pandas as pd

from . import data, paths
from .config import CLASSES, PAD_MULTIPLE
from .metrics import _counts, area_error_pct, boundary_f1, bootstrap_ci, coverage_pct, dice, iou
from .viz import densest_error_window, error_overlay, outline


# ---------------------------------------------------------------- The dataset
def split_summary():
    """One row per split: frames, frames with no graffiti, mean and median coverage, and the mix of strata."""
    rows = data.splits()
    strata = sorted({int(r["stratum"]) for r in rows})
    out = []
    for sp in data.SPLIT_NAMES:
        cov = np.array([r["coverage_pct"] for r in rows if r["split"] == sp])
        st = np.array([int(r["stratum"]) for r in rows if r["split"] == sp])
        out.append({"split": sp, "frames": len(cov), "no graffiti": int((cov == 0).sum()), "mean cov %": round(cov.mean(), 2),
                    "median cov %": round(float(np.median(cov)), 2),
                    **{f"stratum {s}": f"{(st == s).mean():.0%}" for s in strata}})
    return pd.DataFrame(out).set_index("split")


def check_dataset():
    """Sanity checks before training: no duplicate frames, every image present, every frame has a car mask, and every
    mask matches its image's size. Raises on a problem, otherwise returns a short report."""
    rows = data.splits()
    stems_ = [r["stem"] for r in rows]
    assert len(stems_) == len(set(stems_)), "duplicate stems in splits.csv"
    missing_img = [s for s in stems_ if not data.image_path(s).exists()]
    assert not missing_img, f"images missing: {missing_img}"
    bad, missing = [], {c: [] for c in CLASSES}
    for s in stems_:
        hw = data.frame_size(s)
        for c in CLASSES:
            p = data.mask_path(s, c)
            if not p.exists():
                missing[c].append(s)
            else:
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m.shape != hw:
                    bad.append((s, c, m.shape, hw))
    assert not missing["train_car"], f"frames with no car mask: {missing['train_car']}"
    assert not bad, f"mask/image shape mismatches: {bad}"
    # The coverage in splits.csv should match the masks; if not, the labels changed and `prepare` needs to run again
    dev = max(abs(coverage_pct(data.load_mask(r["stem"], "graffiti"), data.load_mask(r["stem"], "train_car")) - r["coverage_pct"])
              for r in rows[::10])
    assert dev < 0.01, "splits.csv coverage is stale: run `python -m graffiti prepare`"
    return {"frames": len(rows), "missing mask files": {c: len(v) for c, v in missing.items()},
            "frames without a marking mask": missing["marking"]}


def frame_sizes():
    """Every main-dataset frame's split, height and width."""
    return pd.DataFrame([{"stem": r["stem"], "split": r["split"], "h": data.frame_size(r["stem"])[0],
                          "w": data.frame_size(r["stem"])[1]} for r in data.splits()]).set_index("stem")


def frame_size_summary(sizes):
    """Frame size ranges, and the largest frame after padding, which sets the GPU memory whole-frame training needs."""
    H, W = sizes["h"].to_numpy(), sizes["w"].to_numpy()
    padded = np.ceil(sizes[["h", "w"]].to_numpy() / PAD_MULTIPLE) * PAD_MULTIPLE
    return {"height": f"{H.min()}–{H.max()} (median {np.median(H):.0f})", "width": f"{W.min()}–{W.max()} (median {np.median(W):.0f})",
            "aspect W/H": f"{np.min(W / H):.2f}–{np.max(W / H):.2f}", "portrait frames": int((H > W).sum()),
            "largest padded frame": f"{int(padded[:, 0].max())}×{int(padded[:, 1].max())}",
            "mean megapixels": round(float((H * W).mean() / 1e6), 2)}


# ---------------------------------------------------------------- Model 1 on val
@data.labels_option
def predict_car_val(run, stems_=None):
    """Predict the val frames with car model `run`: {stem: {"img", "gt" (bool), "prob" (float16)}}.
    labels="v1" / "v2" / "v3" / "current" picks the label version to compare against."""
    from .car import load_car_model, predict_car_prob
    stems_ = data.stems("val") if stems_ is None else stems_
    model = load_car_model(run)
    t0 = time.time()
    out = {}
    for s in stems_:
        img = data.load_image(s)
        out[s] = {"img": img, "gt": data.load_mask(s, "train_car", shape=img.shape[:2]),
                  "prob": predict_car_prob(model, img).astype(np.float16)}
    print(f"{run}: predicted {len(stems_)} frames in {time.time() - t0:.1f}s")
    return out


def threshold_sweep(preds, score_fn, key, thresholds=None, min_gain=0.002):
    """Score every threshold with score_fn(preds, t) and pick the one that maximizes `key`. It stays at 0.5 unless the
    best threshold gains at least min_gain, since smaller gains are just noise in val. Returns (DataFrame, chosen t)."""
    thresholds = np.round(np.arange(0.2, 0.81, 0.05), 2) if thresholds is None else thresholds
    df = pd.DataFrame([{"t": float(t), **score_fn(preds, t)} for t in thresholds]).set_index("t")
    best = float(df[key].idxmax())
    chosen = best if df.loc[best, key] - df.loc[0.5, key] >= min_gain else 0.5
    return df, chosen


def car_sweep_scores(preds, t):
    """The car model's metrics at threshold t, for threshold_sweep."""
    ious, areas, tot = [], [], np.zeros(3)
    for p in preds.values():
        c = np.array(_counts(p["prob"] > t, p["gt"])); tot += c
        ious.append(c[0] / c.sum()); areas.append(100 * (c[1] - c[2]) / (c[0] + c[2]))
    return {"iou": np.mean(ious), "iou_pooled": tot[0] / tot.sum(), "area_abs": np.mean(np.abs(areas)),
            "area_signed": np.mean(areas)}


def car_val_table(preds, threshold):
    """The car model on each val frame: IoU, Dice, boundary F1 and area error. Sorted by area error, worst first,
    because area error is the part that carries into coverage."""
    rows = []
    for s, p in preds.items():
        pr, g = p["prob"] > threshold, p["gt"]
        rows.append({"stem": s, "ls_task_id": data.ls_task_id(s), "iou": iou(pr, g), "dice": dice(pr, g),
                     "bf1_3": boundary_f1(pr, g, 3), "bf1_6": boundary_f1(pr, g, 6), "area_err_pct": area_error_pct(pr, g)})
    return pd.DataFrame(rows).set_index("stem").sort_values("area_err_pct", key=abs, ascending=False)


def _edge_rows(mask, cols):
    """The top and bottom car row in each column of `cols` (NaN where a column has no car)."""
    m = mask[:, cols]
    has = m.any(0)
    top = np.where(has, m.argmax(0), np.nan)
    bot = np.where(has, m.shape[0] - 1 - m[::-1].argmax(0), np.nan)
    return top, bot


def edge_offsets(pred, gt):
    """How far the predicted top and bottom edges sit from the labeled ones, in pixels (the median over the middle 80%
    of the car's width, so the ends don't skew it). top > 0: the predicted top edge is lower than the label's.
    bottom < 0: the prediction stops short of the label's bottom edge. Returns (top, bottom)."""
    xs = np.nonzero(gt.any(0))[0]
    if not len(xs):
        return np.nan, np.nan
    lo, hi = np.percentile(xs, [10, 90]).astype(int)
    cols = np.arange(lo, hi + 1)
    (pt, pb), (gt_t, gt_b) = _edge_rows(pred, cols), _edge_rows(gt, cols)
    with np.errstate(all="ignore"):
        return float(np.nanmedian(pt - gt_t)), float(np.nanmedian(pb - gt_b))


def thin_gaps(mask, k=31):
    """Background pixels that the car outline surrounds or nearly surrounds: enclosed holes of any size, plus notches
    narrower than about k pixels (ladder rungs, grab irons, gaps between trucks). A model tends to fill these in."""
    m = mask.astype(np.uint8)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = np.pad(1 - m, 1, constant_values=1)  # add a background border so the flood fill starts outside the car
    cv2.floodFill(bg, None, (0, 0), 0)  # clears the outside background; only the enclosed holes stay 1
    return (closed.astype(bool) | bg[1:-1, 1:-1].astype(bool)) & ~mask.astype(bool)


def car_gap_table(preds, threshold):
    """How much the car model fills in the gaps from thin_gaps, per val frame. filled_pct_of_gaps is the share of gap
    pixels it calls car; filled_pct_of_car is how much that inflates the car's area."""
    rows = []
    for s, p in preds.items():
        pr, g = p["prob"] > threshold, p["gt"]
        gaps = thin_gaps(g)
        filled = pr & gaps
        rows.append({"stem": s, "gap_px": int(gaps.sum()), "filled_pct_of_gaps": 100 * filled.sum() / max(gaps.sum(), 1),
                     "filled_pct_of_car": 100 * filled.sum() / g.sum()})
    return pd.DataFrame(rows).set_index("stem").sort_values("filled_pct_of_car", ascending=False)


def save_worst_frames(preds_or_rows, out_dir, n, kind="car", threshold=0.5):
    """Save error overlays of the n worst frames to out_dir, each as the whole frame plus a zoom on its errors.
    preds_or_rows: (predictions from predict_car_val / predict_graffiti_val, the matching val table).
    Returns [(rank, stem, full, zoom)] for plotting."""
    import shutil
    preds, table = preds_or_rows
    out_dir = paths.ROOT / out_dir if not str(out_dir).startswith("/") else out_dir
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    shown = []
    for rank, s in enumerate(table.index[:n], 1):
        p = preds[s]
        if kind == "car":
            pr, g = p["prob"] > threshold, p["gt"]
            ov = error_overlay(p["img"], pr, g)
            color = (255, 255, 0)
        else:
            care = p["gt"]["care"]
            pr, g = (p["prob"].astype(np.float32) > threshold) & care, p["gt"]["graffiti"] & care
            ov = error_overlay(p["img"], pr, g)
            outline(ov, p["gt"]["marking"], (255, 230, 0)); outline(ov, p["gt"]["train_car"], (255, 255, 255))
            color = (255, 0, 255)
        y0, y1, x0, x1 = densest_error_window(pr, g)
        zoom = ov[y0:y1, x0:x1]
        full = ov.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), color, 4)
        base = out_dir / f"{rank:02d}_{s}_task{data.ls_task_id(s)}"
        cv2.imwrite(f"{base}.png", cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{base}_zoom.png", cv2.cvtColor(zoom, cv2.COLOR_RGB2BGR))
        shown.append((rank, s, full, zoom))
    print(f"full-resolution overlays + zooms -> {out_dir}/")
    return shown


# ---------------------------------------------------------------- Model 2 on val
@data.labels_option
def predict_graffiti_val(run, stems_=None, margin=20):
    """Predict the val frames with graffiti model `run`:
    {stem: {"img", "gt": {graffiti, marking, train_car, care}, "prob" (float16)}}.
    "care" is the region that's scored. labels= picks the label version, as in predict_car_val."""
    from .seg import load_graffiti_model, predict_graffiti_prob
    stems_ = data.stems("val") if stems_ is None else stems_
    model = load_graffiti_model(run)
    t0 = time.time()
    out = {}
    for s in stems_:
        img = data.load_image(s)
        gt = data.load_masks(s, shape=img.shape[:2])
        gt["care"] = data.care_region(gt["train_car"], margin)  # only the car plus a margin is scored
        out[s] = {"img": img, "gt": gt, "prob": predict_graffiti_prob(model, img)[0].astype(np.float16)}
    print(f"{run}: predicted {len(stems_)} frames in {time.time() - t0:.1f}s")
    return out


def graffiti_sweep_scores(preds, t):
    """The graffiti model's metrics at threshold t, for threshold_sweep."""
    from .seg import graffiti_frame_stats
    st = [graffiti_frame_stats(p["prob"].astype(np.float32), p["gt"], t) for p in preds.values()]
    tot = {k: sum(r[k] for r in st) for k in ("tp", "fp", "fn", "marking_px", "marking_fp_px")}
    return {"iou_pooled": tot["tp"] / max(tot["tp"] + tot["fp"] + tot["fn"], 1),
            "cov_mae": np.mean([abs(r["cov_err"]) for r in st]), "cov_bias": np.mean([r["cov_err"] for r in st]),
            "marking_fp": tot["marking_fp_px"] / max(tot["marking_px"], 1)}


def graffiti_val_table(preds, threshold):
    """The graffiti model on each val frame: coverage and its error, IoU, Dice, boundary F1, and how many marking
    pixels it calls graffiti. Sorted by coverage error, worst first."""
    from .seg import graffiti_frame_stats
    rows = []
    for s, p in preds.items():
        prob = p["prob"].astype(np.float32)
        r = {"stem": s, "ls_task_id": data.ls_task_id(s), "ls_inner_id": data.ls_inner_id(s),
             **graffiti_frame_stats(prob, p["gt"], threshold)}
        pr, g = (prob > threshold) & p["gt"]["care"], p["gt"]["graffiti"] & p["gt"]["care"]
        r.update(iou=iou(pr, g), dice=dice(pr, g), bf1_3=boundary_f1(pr, g, 3),
                 marking_fp_pct=100 * r["marking_fp_px"] / r["marking_px"] if r["marking_px"] else np.nan)
        rows.append(r)
    return pd.DataFrame(rows).set_index("stem").sort_values("cov_err", key=abs, ascending=False)


def graffiti_val_summary(table):
    """The headline numbers for one run, from its graffiti_val_table."""
    tagged, clean = table[table.tp + table.fn > 0], table[table.tp + table.fn == 0]
    m, lo, hi = bootstrap_ci(table.cov_err.abs())
    return {"frames": len(table), "with graffiti": len(tagged), "clean": len(clean),
            "pooled IoU": table.tp.sum() / (table.tp.sum() + table.fp.sum() + table.fn.sum()),
            "mean IoU (tagged)": np.nanmean(tagged.iou), "mean Dice (tagged)": np.nanmean(tagged.dice),
            "BF1@3 (tagged)": np.nanmean(tagged.bf1_3), "coverage MAE pp": m, "MAE 95% CI": f"{lo:.2f}–{hi:.2f}",
            "bias pp": table.cov_err.mean(), "max |err| pp": table.cov_err.abs().max(),
            "clean: mean predicted cov %": clean.pred_cov.mean() if len(clean) else np.nan,
            "marking px called graffiti": table.marking_fp_px.sum() / max(table.marking_px.sum(), 1)}


@data.labels_option
def inspect_task(task_id, run, threshold=0.5, win=(300, 480), margin=20):
    """Look at one frame up close: predict it with graffiti model `run`, looked up by its Label Studio task ID.
    Returns (stats, full overlay, zoom) for plots.task_figure."""
    from .seg import graffiti_frame_stats, load_graffiti_model, predict_graffiti_prob
    s = data.stem_of_task(task_id)
    if s is None:
        raise KeyError(f"no frame for Label Studio task {task_id}; train-car tasks run 161-499 (some ids are unused)")
    split = data.split_of(s)
    if split == "test":
        print("note: test frame. Look, but don't use it to choose labels, thresholds or runs.")
    img = data.load_image(s)
    gt = data.load_masks(s, shape=img.shape[:2])
    gt["care"] = data.care_region(gt["train_car"], margin)
    prob = predict_graffiti_prob(load_graffiti_model(run), img)[0]
    pr, g = (prob > threshold) & gt["care"], gt["graffiti"] & gt["care"]
    st = graffiti_frame_stats(prob, gt, threshold)
    st.update(stem=s, split=split, ls_task_id=int(task_id), ls_inner_id=data.ls_inner_id(s), run=run, threshold=threshold,
              iou=iou(pr, g) if g.any() else np.nan,
              marking_fp_pct=100 * st["marking_fp_px"] / st["marking_px"] if st["marking_px"] else np.nan)
    ov = error_overlay(img, pr, g)
    outline(ov, gt["marking"], (255, 230, 0)); outline(ov, gt["train_car"], (255, 255, 255))
    y0, y1, x0, x1 = densest_error_window(pr, g, win)
    full = ov.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (255, 0, 255), 4)
    return st, full, ov[y0:y1, x0:x1]


# ---------------------------------------------------------------- Choosing the graffiti threshold over several seeds
# Everything is computed from one long table of per-frame pixel counts at every threshold, for every seed. Predicting
# is the slow part, so it runs once and the table is cached.
SWEEP_THRESHOLDS = tuple(float(t) for t in np.round(np.arange(0.2, 0.81, 0.05), 2))
FRAME_COLS = ["run", "stem", "ls_task_id", "t", "tp", "fp", "fn", "gt_cov", "pred_cov", "cov_err", "marking_px",
              "marking_fp_px"]


def _count_above(prob, mask, thr):
    """For each threshold t, the number of pixels in `mask` with prob > t, in a single pass over the pixels."""
    idx = np.searchsorted(thr, prob[mask], side="left")  # how many thresholds are strictly below each pixel's prob
    n = np.bincount(idx, minlength=len(thr) + 1)
    return np.cumsum(n[::-1])[::-1][1:]  # for threshold j: the pixels with idx > j


def frame_stats_all_t(prob, gt, thresholds=SWEEP_THRESHOLDS):
    """seg.graffiti_frame_stats for every threshold at once, which is much faster than one call per threshold.
    Returns one dict per threshold."""
    thr = np.asarray(thresholds, np.float32)
    prob = prob.astype(np.float32)
    care = gt.get("care", np.ones_like(gt["graffiti"]))
    g, car = gt["graffiti"] & care, gt["train_car"]
    mark = gt["marking"] & ~g
    n_car = max(int(car.sum()), 1)
    tp, above = _count_above(prob, g, thr), _count_above(prob, care, thr)
    car_pred = _count_above(prob, car & care, thr)
    mark_fp = _count_above(prob, mark & care, thr)
    n_g, gt_cov = int(g.sum()), 100.0 * (g & car).sum() / n_car
    return [{"t": float(t), "tp": int(tp[j]), "fp": int(above[j] - tp[j]), "fn": n_g - int(tp[j]), "gt_cov": gt_cov,
             "pred_cov": 100.0 * car_pred[j] / n_car, "cov_err": 100.0 * car_pred[j] / n_car - gt_cov,
             "marking_px": int(mark.sum()), "marking_fp_px": int(mark_fp[j])} for j, t in enumerate(thresholds)]


def threshold_frames(runs, labels, runs_root=None, cache=None, thresholds=SWEEP_THRESHOLDS, margin=20):
    """Score every val frame of every run at every threshold, against `labels` (the runs' own label version).
    Returns one row per (run, frame, threshold), with the columns in FRAME_COLS. Runs are predicted one at a time
    and their predictions dropped, to keep memory down.
    runs_root: read the runs from this folder instead of paths.RUNS (for example paths.ROOT / "runs-hpc").
    cache: a CSV path. It's reused if it holds exactly these runs and thresholds, and rewritten otherwise."""
    from pathlib import Path
    runs = list(runs)
    if cache is not None and Path(cache).exists():
        df = pd.read_csv(cache, dtype={"stem": str})
        if sorted(df.run.unique()) == sorted(runs) and sorted(df.t.unique()) == sorted(thresholds):
            print(f"{cache}: cached, {len(runs)} runs")
            return df
    old = paths.RUNS
    if runs_root is not None:
        paths.RUNS = Path(runs_root)
    try:
        rows = []
        for r in runs:
            preds = predict_graffiti_val(r, labels=labels, margin=margin)
            for s, p in preds.items():
                tid = data.ls_task_id(s)
                rows += [{"run": r, "stem": s, "ls_task_id": tid, **st} for st in frame_stats_all_t(p["prob"], p["gt"], thresholds)]
            del preds
    finally:
        paths.RUNS = old
    df = pd.DataFrame(rows)[FRAME_COLS]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def _subset(frames, tasks=None, without=None):
    """Keep only the rows for `tasks`, and drop the ones for `without` (both Label Studio task IDs)."""
    if tasks is not None:
        frames = frames[frames.ls_task_id.isin(tasks)]
    if without is not None:
        frames = frames[~frames.ls_task_id.isin(without)]
    return frames


def per_run_curves(frames, tasks=None, without=None):
    """For each run and threshold: pooled IoU, coverage MAE, median |error| and bias (pp), and the share of marking
    pixels called graffiti."""
    f = _subset(frames, tasks, without).assign(abs_err=lambda d: d.cov_err.abs())
    g = f.groupby(["run", "t"])
    s = g[["tp", "fp", "fn", "marking_px", "marking_fp_px"]].sum()
    return pd.DataFrame({"pooled_iou": s.tp / (s.tp + s.fp + s.fn).clip(lower=1), "cov_mae": g.abs_err.mean(),
                         "cov_median_abs": g.abs_err.median(), "cov_bias": g.cov_err.mean(),
                         "marking_fp": s.marking_fp_px / s.marking_px.clip(lower=1)})


def threshold_curves(frames, tasks=None, without=None):
    """For each threshold, the mean and sd over runs of every per_run_curves metric (columns '<metric>' and
    '<metric> sd')."""
    c = per_run_curves(frames, tasks, without).groupby("t")
    m, sd = c.mean(), c.std(ddof=1)
    return pd.concat([m, sd.add_suffix(" sd")], axis=1)[[x for k in m.columns for x in (k, f"{k} sd")]]


def _paired_t(d):
    """Paired t statistic of the differences d (mean / standard error)."""
    d = np.asarray(d, float)
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else (np.inf if d.mean() > 0 else -np.inf if d.mean() < 0 else 0.0)


def heldout_gain(frames, base=0.5, n_splits=200, seed=0):
    """Is the gain from a new threshold real, or just from picking it on the same frames it's scored on?
    Repeatedly split val in half, choose the threshold on one half (lowest mean coverage MAE over runs) and measure its
    gain over `base` on the other half. Returns (mean gain in pp, share of halves that chose `base`, all the gains)."""
    abs_err = frames.assign(a=frames.cov_err.abs()).pivot_table(index="t", columns="stem", values="a", aggfunc="mean")
    stems_ = abs_err.columns.to_numpy()
    rng = np.random.default_rng(seed)
    gains, stay = [], 0
    for _ in range(n_splits):
        a = rng.permutation(len(stems_))
        for pick, score in ((a[: len(a) // 2], a[len(a) // 2:]), (a[len(a) // 2:], a[: len(a) // 2])):
            t = float(abs_err.iloc[:, pick].mean(axis=1).idxmin())
            sc = abs_err.iloc[:, score].mean(axis=1)
            gains.append(sc.loc[base] - sc.loc[t]); stay += t == base
    gains = np.array(gains)
    return float(gains.mean()), stay / len(gains), gains


def threshold_decision(frames, replicate=None, base=0.5, min_gain=0.05, iou_tol=0.002, min_t=2.0, n_splits=200):
    """Decide whether to move the threshold off `base`, using a rule fixed before looking at the results.
    t* is the threshold with the lowest coverage MAE, averaged over runs. The threshold only moves to t* if:
      - the gain, MAE(base) - MAE(t*), is positive in every run, with paired t >= min_t and a mean of >= min_gain pp;
      - pooled IoU at t* is no more than iou_tol below its value at `base`;
      - the gain holds on held-out frames (heldout_gain);
      - and, if `replicate` is given (the same config trained on another GPU), the gain at t* is positive there too.
    Returns (chosen threshold, table of checks, per-run table)."""
    pr = per_run_curves(frames)
    mae, iou_ = pr.cov_mae.unstack("run"), pr.pooled_iou.unstack("run")
    t_star = float(mae.mean(axis=1).idxmin())
    gain = mae.loc[base] - mae.loc[t_star]
    d_iou = iou_.loc[t_star].mean() - iou_.loc[base].mean()
    held, stay, _ = heldout_gain(frames, base, n_splits)
    checks = [("t* (lowest mean coverage MAE)", t_star, None),
              ("gain > 0 in every run", f"{int((gain > 0).sum())}/{len(gain)}", bool((gain > 0).all())),
              (f"paired t ≥ {min_t}", round(_paired_t(gain), 2), bool(_paired_t(gain) >= min_t)),
              (f"mean gain ≥ {min_gain} pp", round(gain.mean(), 4), bool(gain.mean() >= min_gain)),
              (f"pooled IoU change ≥ −{iou_tol}", round(d_iou, 4), bool(d_iou >= -iou_tol)),
              ("held-out gain > 0 pp", round(held, 4), bool(held > 0)),
              ("held-out: share of halves choosing base", round(stay, 2), None)]
    rep_gain = None
    if replicate is not None:
        rm = per_run_curves(replicate).cov_mae.unstack("run")
        rep_gain = rm.loc[base] - rm.loc[t_star]
        checks.append(("replication: mean gain at t* > 0 pp", round(rep_gain.mean(), 4), bool(rep_gain.mean() > 0)))
        checks.append(("replication: runs with gain > 0", f"{int((rep_gain > 0).sum())}/{len(rep_gain)}", None))
    else:
        checks.append(("replication", "not run", False))
    checks = pd.DataFrame(checks, columns=["check", "value", "pass"]).set_index("check")
    move = t_star != base and checks["pass"].dropna().all()
    per_run = pd.DataFrame({"own best t": mae.idxmin(), f"MAE @ {base}": mae.loc[base], f"MAE @ {t_star}": mae.loc[t_star],
                            "gain pp": gain, f"IoU @ {base}": iou_.loc[base], f"IoU @ {t_star}": iou_.loc[t_star]})
    return (t_star if move else base), checks, per_run


# ---------------------------------------------------------------- Seed ensembles and flip test-time augmentation
# Can the seeds we already trained do better together? No extra training: each saved seed predicts every val frame,
# both as it is and flipped horizontally (the flip is undone before averaging). Four variants are scored, the same way
# as single runs (labeled car mask, car plus margin):
#   single        each run on its own
#   flip          each run, averaging the frame and its flipped copy
#   ens           the average probability of all runs
#   ens+flip      the average of all runs on both copies
ENSEMBLE_THRESHOLDS = (0.4, 0.45, 0.5, 0.55, 0.6)  # 0.5 is the one used; the rest show whether averaging shifts it


def ensemble_frames(runs, labels, runs_root=None, cache=None, thresholds=ENSEMBLE_THRESHOLDS, margin=20):
    """Score every val frame for each run and variant, plus the ensembles (as run "ensemble"). Returns one row per
    (run, variant, frame, threshold). All runs are loaded at once, so each frame is read only once.
    runs_root and cache work as in threshold_frames."""
    from pathlib import Path
    from .seg import load_graffiti_model, predict_graffiti_prob
    runs = list(runs)
    if cache is not None and Path(cache).exists():
        df = pd.read_csv(cache, dtype={"stem": str})
        if sorted(set(df.run) - {"ensemble"}) == sorted(runs) and sorted(df.t.unique()) == sorted(thresholds):
            print(f"{cache}: cached, {len(runs)} runs")
            return df
    old = paths.RUNS
    if runs_root is not None:
        paths.RUNS = Path(runs_root)
    try:
        models = {r: load_graffiti_model(r) for r in runs}
    finally:
        paths.RUNS = old
    rows, t0 = [], time.time()
    with data.use_labels(labels):
        for s in data.stems("val"):
            img = data.load_image(s)
            gt = data.load_masks(s, shape=img.shape[:2])
            gt["care"] = data.care_region(gt["train_car"], margin)
            flipped = np.ascontiguousarray(img[:, ::-1])
            probs = {}
            for r, m in models.items():
                p = predict_graffiti_prob(m, img)[0]
                pf = predict_graffiti_prob(m, flipped)[0][:, ::-1]
                probs[r] = {"single": p, "flip": (p + pf) / 2}
            variants = [(r, v, probs[r][v]) for r in runs for v in ("single", "flip")]
            variants += [("ensemble", "ens", np.mean([probs[r]["single"] for r in runs], 0)),
                         ("ensemble", "ens+flip", np.mean([probs[r]["flip"] for r in runs], 0))]
            tid = data.ls_task_id(s)
            for r, v, p in variants:
                rows += [{"run": r, "variant": v, "stem": s, "ls_task_id": tid, **st} for st in frame_stats_all_t(p, gt, thresholds)]
    print(f"ensemble: {len(runs)} runs x {len(data.stems('val'))} frames x 2 copies in {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows)[["variant"] + FRAME_COLS]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def _variant_metrics(f):
    """Pooled IoU, coverage error stats and marking false alarms over a set of frame rows."""
    f = f.assign(abs_err=f.cov_err.abs())
    tp, fp, fn = f.tp.sum(), f.fp.sum(), f.fn.sum()
    return {"pooled_iou": tp / max(tp + fp + fn, 1), "cov_mae": f.abs_err.mean(), "cov_median_abs": f.abs_err.median(),
            "cov_bias": f.cov_err.mean(), "worst": f.abs_err.max(),
            "marking_fp": f.marking_fp_px.sum() / max(f.marking_px.sum(), 1)}


def ensemble_table(frames, t=0.5, tasks=None, without=None):
    """One row per variant at threshold t. "single" and "flip" show the mean and sd over runs; the ensembles are one
    model each."""
    f = _subset(frames[frames.t == t], tasks, without)
    out = {}
    for v in ("single", "flip"):
        per = pd.DataFrame({r: _variant_metrics(g) for r, g in f[f.variant == v].groupby("run")}).T
        out[v] = per.mean()
        out[f"{v} sd"] = per.std(ddof=1)
    for v in ("ens", "ens+flip"):
        out[v] = pd.Series(_variant_metrics(f[f.variant == v]))
    return pd.DataFrame(out).T


def ensemble_per_run(frames, t=0.5):
    """Each run with and without flipping: pooled IoU, coverage MAE and the change."""
    f = frames[frames.t == t]
    rows = {}
    for r, g in f[f.run != "ensemble"].groupby("run"):
        a, b = _variant_metrics(g[g.variant == "single"]), _variant_metrics(g[g.variant == "flip"])
        rows[r] = {"IoU single": a["pooled_iou"], "IoU flip": b["pooled_iou"], "MAE single": a["cov_mae"],
                   "MAE flip": b["cov_mae"], "MAE change": b["cov_mae"] - a["cov_mae"]}
    return pd.DataFrame(rows).T


def ensemble_decision(frames, t=0.5, min_gain=0.05, iou_tol=0.002, min_t=2.0, n_boot=2000, seed=0):
    """Decide whether flipping or ensembling is worth it, using a rule fixed before looking at the results.
    flip        is adopted if coverage MAE drops in at least 4 of the runs, with paired t <= -min_t, and pooled IoU
                (mean over runs) drops by no more than iou_tol.
    ens(+flip)  is adopted if its coverage MAE is at least min_gain pp below the average single run's, the 95%
                bootstrap CI over frames of that change lies below 0, and its pooled IoU is no more than iou_tol lower.
    Ensembles are compared with the average single run, since that's what one model can be expected to score.
    Returns (table of checks, verdict per candidate)."""
    f = frames[frames.t == t].assign(a=lambda d: d.cov_err.abs())
    tab = ensemble_table(frames, t)
    pr = ensemble_per_run(frames, t)
    rows = []
    d = pr["MAE change"]
    rows += [("flip", "runs with lower MAE", f"{int((d < 0).sum())}/{len(d)}", bool((d < 0).sum() >= min(4, len(d)))),
             ("flip", f"paired t ≤ −{min_t}", round(_paired_t(d), 2), bool(_paired_t(d) <= -min_t)),
             ("flip", f"pooled IoU change ≥ −{iou_tol}", round(tab.loc["flip", "pooled_iou"] - tab.loc["single", "pooled_iou"], 4),
              bool(tab.loc["flip", "pooled_iou"] - tab.loc["single", "pooled_iou"] >= -iou_tol))]
    single = f[f.variant == "single"].groupby("stem").a.mean()  # each frame's |error|, averaged over the single runs
    rng = np.random.default_rng(seed)
    for v in ("ens", "ens+flip"):
        diff = (f[f.variant == v].set_index("stem").a - single).to_numpy()
        boot = np.array([diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        gain = tab.loc["single", "cov_mae"] - tab.loc[v, "cov_mae"]
        d_iou = tab.loc[v, "pooled_iou"] - tab.loc["single", "pooled_iou"]
        rows += [(v, f"MAE gain ≥ {min_gain} pp", round(gain, 4), bool(gain >= min_gain)),
                 (v, "95% CI of the per-frame change below 0", f"[{lo:+.3f}, {hi:+.3f}]", bool(hi < 0)),
                 (v, f"pooled IoU change ≥ −{iou_tol}", round(d_iou, 4), bool(d_iou >= -iou_tol))]
    checks = pd.DataFrame(rows, columns=["candidate", "check", "value", "pass"]).set_index(["candidate", "check"])
    verdict = checks["pass"].groupby(level="candidate").all()
    return checks, verdict


def ensemble_size_frames(runs, labels, runs_root=None, cache=None, t=0.5, margin=20):
    """How many models does an ensemble need? Scores every subset of `runs`, from 1 model up to all of them (average
    probability, threshold t, no flip), on every val frame. Columns: k (subset size), members, then FRAME_COLS."""
    from itertools import combinations
    from pathlib import Path
    from .seg import load_graffiti_model, predict_graffiti_prob
    runs = list(runs)
    if cache is not None and Path(cache).exists():
        print(f"{cache}: cached")
        return pd.read_csv(cache, dtype={"stem": str})
    old = paths.RUNS
    if runs_root is not None:
        paths.RUNS = Path(runs_root)
    try:
        models = {r: load_graffiti_model(r) for r in runs}
    finally:
        paths.RUNS = old
    subsets = [c for k in range(1, len(runs) + 1) for c in combinations(runs, k)]
    rows = []
    with data.use_labels(labels):
        for s in data.stems("val"):
            img = data.load_image(s)
            gt = data.load_masks(s, shape=img.shape[:2])
            gt["care"] = data.care_region(gt["train_car"], margin)
            probs = {r: predict_graffiti_prob(m, img)[0] for r, m in models.items()}
            tid = data.ls_task_id(s)
            for c in subsets:
                st = frame_stats_all_t(np.mean([probs[r] for r in c], 0), gt, (t,))[0]
                rows.append({"k": len(c), "members": "+".join(r.rsplit("_s", 1)[1] for r in c), "run": "", "stem": s,
                             "ls_task_id": tid, **st})
    df = pd.DataFrame(rows)[["k", "members"] + FRAME_COLS]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def ensemble_size_table(frames):
    """For each ensemble size: the mean, sd, min and max over all subsets of that size, for pooled IoU and coverage
    MAE."""
    per = pd.DataFrame({m: {"k": g.k.iloc[0], **_variant_metrics(g)} for m, g in frames.groupby("members")}).T
    per = per.astype(float)
    agg = per.groupby("k")[["pooled_iou", "cov_mae", "cov_median_abs", "worst"]].agg(["mean", "std", "min", "max"])
    agg.insert(0, ("subsets", ""), per.groupby("k").size())
    return agg


def aug_preview(stems_, aug_name="strong", n=5, seed=0):
    """A figure for checking an augmentation preset by eye before training with it: for each frame, one training crop
    centered on graffiti, followed by n random augmentations of it, with the label outlined in white. If a person can't
    see the graffiti anymore, the augmentation is too strong."""
    import matplotlib.pyplot as plt
    from .seg import GRAF_AUGS, GraffitiCropDataset
    from .viz import outline
    aug = GRAF_AUGS[aug_name]
    ds = GraffitiCropDataset(stems_, None, seed=seed)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(stems_), n + 1, figsize=(3.2 * (n + 1), 3.3 * len(stems_)), squeeze=False)
    for row, s in zip(axes, stems_):
        img, m = ds.data[s]
        while True:
            y0, x0, ch, cw, kind = ds.crop_box(s, rng)
            if kind == "graffiti" or not len(ds.coords[s]["graffiti"]):
                break
        im, g = img[y0:y0 + ch, x0:x0 + cw], m["graffiti"][y0:y0 + ch, x0:x0 + cw].astype(np.uint8)
        for j, a in enumerate(row):
            out = {"image": im, "masks": [g]} if j == 0 else aug(image=im, masks=[g])
            x = out["image"].copy(); outline(x, np.asarray(out["masks"][0]).astype(bool), (255, 255, 255))
            a.imshow(x); a.axis("off")
            a.set_title(f"task {data.ls_task_id(s)}: original" if j == 0 else f"{aug_name} #{j}", fontsize=9)
    fig.tight_layout()
    return fig


def ensemble_compare(base, new, subsets=None, without=None, t=0.5, n_boot=4000, seed=0):
    """Compare two configs as ensembles (each from ensemble_frames), with their average single run alongside.
    For all of val and each subset ({title: task IDs}): pooled IoU and coverage MAE, plus a 95% bootstrap CI over
    frames for the change in |coverage error| (new - base). Returns a DataFrame."""
    sets = {"All val": None, **(subsets or {})}
    rows = []
    rng = np.random.default_rng(seed)
    for title, tasks in sets.items():
        kw = dict(tasks=tasks, without=without)
        b, n = ensemble_table(base, t, **kw), ensemble_table(new, t, **kw)
        fb = _subset(base[(base.t == t) & (base.variant == "ens")], tasks, without).set_index("stem")
        fn = _subset(new[(new.t == t) & (new.variant == "ens")], tasks, without).set_index("stem")
        d = (fn.cov_err.abs() - fb.cov_err.abs()).dropna().to_numpy()
        boot = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"subset": title, "frames": len(d),
                     "IoU single base": b.loc["single", "pooled_iou"], "IoU single new": n.loc["single", "pooled_iou"],
                     "IoU ens base": b.loc["ens", "pooled_iou"], "IoU ens new": n.loc["ens", "pooled_iou"],
                     "MAE single base": b.loc["single", "cov_mae"], "MAE single new": n.loc["single", "cov_mae"],
                     "MAE ens base": b.loc["ens", "cov_mae"], "MAE ens new": n.loc["ens", "cov_mae"],
                     "MAE ens change": d.mean(), "95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
    return pd.DataFrame(rows).set_index("subset")
