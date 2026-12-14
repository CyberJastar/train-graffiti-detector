"""Tables for comparing Model 2 runs. Each function takes scored runs ({run name: summary}, from experiments.score or
contact.score_run) and returns a pandas DataFrame, which the notebook displays and the CLI saves as CSV.

    base, new = experiments.score(BASELINE), experiments.score(CROP768)
    summary_table(new, stats=True)
    show(compare_runs(base, new, subsets={"Autoracks": AUTORACK_TASKS}))
    per_frame_errors({"baseline": base, "768 crops": new}, WATCH_TASKS)
"""
import csv

import numpy as np
import pandas as pd

from .metrics import welch_t

# The headline metrics, as (key in summary.json, column title, format)
SUMMARY_COLS = [("pooled_iou", "pooled IoU", "{:.4f}"), ("mean_iou_frames_with_graffiti", "mean IoU", "{:.3f}"),
                ("coverage_mae_pp", "cov MAE pp", "{:.3f}"), ("coverage_bias_pp", "bias pp", "{:+.3f}"),
                ("max_abs_cov_err_pp", "worst pp", "{:.2f}")]
SUBSET_COLS = [("pooled IoU", "{:.4f}"), ("cov MAE pp", "{:.3f}"), ("bias pp", "{:+.3f}")]


def show(obj, title=None):
    """Show a DataFrame, or a dict of {title: DataFrame}: as a table in Jupyter, as plain text anywhere else."""
    items = obj.items() if isinstance(obj, dict) else [(title, obj)]
    try:
        from IPython import get_ipython
        in_notebook = get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except ImportError:
        in_notebook = False
    for t, df in items:
        if in_notebook:
            from IPython.display import Markdown, display
            if t:
                display(Markdown(f"**{t}**"))
            display(df)
        else:
            if t:
                print(f"\n{t}")
            print(df.to_string() if hasattr(df, "to_string") else df)


def summary_table(summaries, stats=False):
    """One row per run. stats=True adds mean and sd rows, for the seeds of one config."""
    df = pd.DataFrame({h: [s[k] for s in summaries.values()] for k, h, _ in SUMMARY_COLS}, index=list(summaries))
    if stats and len(df) > 1:
        df.loc["mean"] = df.iloc[:len(summaries)].mean()
        df.loc["sd"] = df.iloc[:len(summaries)].std(ddof=1)
    return df.round({"pooled IoU": 4, "mean IoU": 4, "cov MAE pp": 3, "bias pp": 3, "worst pp": 2})


def _mean_sd(v, fmt):
    v = np.asarray(v, float)
    return fmt.format(v.mean()) + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")


def _compare_rows(rows, label_base, label_new):
    """Turn [(metric, fmt, base values, new values)] into a table of mean ± sd, the change and Welch's t."""
    out = []
    for h, fmt, a, b in rows:
        a, b = np.asarray(a, float), np.asarray(b, float)
        out.append({"metric": h, label_base: _mean_sd(a, fmt), label_new: _mean_sd(b, fmt),
                    "change": round(b.mean() - a.mean(), 4),
                    "Welch t": round(welch_t(a, b), 1) if len(a) > 1 and len(b) > 1 else np.nan})
    return pd.DataFrame(out).set_index("metric")


def per_frame(runs):
    """Each run's per-frame scores: {run: {task id: per_frame.csv row}}."""
    return {n: {int(r["ls_task_id"]): r for r in csv.DictReader(open(s["dir"] / "per_frame.csv"))} for n, s in runs.items()}


def subset_metrics(pf_runs, tasks):
    """Pooled IoU, coverage MAE and coverage bias over just these val tasks, one row per run: shape (n_runs, 3)."""
    out = []
    for p in pf_runs.values():
        tp, fp, fn = (sum(int(p[t][k]) for t in tasks) for k in ("tp", "fp", "fn"))
        out.append((tp / (tp + fp + fn) if tp + fp + fn else np.nan, np.mean([abs(float(p[t]["cov_err"])) for t in tasks]),
                    np.mean([float(p[t]["cov_err"]) for t in tasks])))
    return np.array(out)


def median_abs_error(pf_runs, tasks=None):
    """Each run's median |coverage error| (pp) over the given val tasks (all of them by default). Reported next to the
    mean because a single bad frame can't dominate it."""
    return np.array([np.median([abs(float(p[t]["cov_err"])) for t in (tasks or p)]) for p in pf_runs.values()])


def compare_runs(base, new, subsets=None, label_base="baseline", label_new="new", without=None):
    """Compare two sets of seeds: mean ± sd, the change and Welch's t, on all of val and then on each subset and the
    rest. Returns {title: DataFrame}.
    subsets: {title: [Label Studio task IDs]}, for frame types worth looking at separately.
    without: {label: [task IDs]} adds rows for all of val without those frames, to see how much they move the result.
    That's a sanity check only, never a reason to choose."""
    pb, pn = per_frame(base), per_frame(new)
    all_tasks = list(next(iter(pb.values())))
    rows = [(h, fmt, [s[k] for s in base.values()], [s[k] for s in new.values()]) for k, h, fmt in SUMMARY_COLS]
    rows.insert(3, ("cov median |err| pp", "{:.3f}", median_abs_error(pb), median_abs_error(pn)))
    for label, drop in (without or {}).items():
        missing = [t for t in drop if t not in all_tasks]
        if missing:
            raise KeyError(f"without {label}: not val tasks: {missing}")
        keep = [t for t in all_tasks if t not in drop]
        sb, sn = subset_metrics(pb, keep), subset_metrics(pn, keep)
        rows += [(f"pooled IoU without {label}", "{:.4f}", sb[:, 0], sn[:, 0]),
                 (f"cov MAE pp without {label}", "{:.3f}", sb[:, 1], sn[:, 1])]
    out = {"All val": _compare_rows(rows, label_base, label_new)}
    if subsets:
        covered = set()
        for title, tasks in subsets.items():
            missing = [t for t in tasks if t not in all_tasks]
            if missing:
                raise KeyError(f"{title}: not val tasks: {missing}")
            covered |= set(tasks)
            sb, sn = subset_metrics(pb, tasks), subset_metrics(pn, tasks)
            out[f"{title} ({len(tasks)})"] = _compare_rows(
                [(h, fmt, sb[:, j], sn[:, j]) for j, (h, fmt) in enumerate(SUBSET_COLS)], label_base, label_new)
        rest = [t for t in all_tasks if t not in covered]
        sb, sn = subset_metrics(pb, rest), subset_metrics(pn, rest)
        out[f"Other ({len(rest)})"] = _compare_rows(
            [(h, fmt, sb[:, j], sn[:, j]) for j, (h, fmt) in enumerate(SUBSET_COLS)], label_base, label_new)
    return out


def best_last_table(runs):
    """The saved (best) epoch against the last epoch trained, per run, from the val metrics logged in history.csv.
    If the last epoch is about as good as the best one, the model doesn't need its checkpoint picked on val."""
    from .runs import run_dir
    rows = []
    for name in runs:
        h = pd.read_csv(run_dir(name) / "history.csv")
        b, l = h.loc[h["val_iou_pooled"].idxmax()], h.iloc[-1]
        rows.append({"run": name, "epochs run": len(h), "best epoch": int(b["epoch"]),
                     "LR at best (% of peak)": 100 * b["lr"] / h["lr"].max(),
                     "IoU best": b["val_iou_pooled"], "IoU last": l["val_iou_pooled"],
                     "cov MAE best": b["val_cov_mae"], "cov MAE last": l["val_cov_mae"]})
    df = pd.DataFrame(rows).set_index("run")
    if len(df) > 1:
        df.loc["mean"] = df.mean()
    return df.round({"epochs run": 1, "best epoch": 1, "LR at best (% of peak)": 0, "IoU best": 4, "IoU last": 4,
                     "cov MAE best": 3, "cov MAE last": 3})


def per_frame_errors(runs_by_label, tasks):
    """Coverage error (pp) on specific frames, for each set of runs: the mean, then each seed's error in brackets.
    Also the mean IoU."""
    pfs = {lab: per_frame(r) for lab, r in runs_by_label.items()}
    f = lambda v: float(v) if v not in ("", "nan", None) else np.nan
    rows = []
    for t in tasks:
        r0 = next(iter(next(iter(pfs.values())).values()))[t]
        row = {"task": t, "frame": r0["stem"], "GT cov %": round(float(r0["gt_cov"]), 1)}
        for lab, pf in pfs.items():
            e = [float(p[t]["cov_err"]) for p in pf.values()]
            row[f"{lab}: cov err pp"] = f"{np.mean(e):+.2f} [{' '.join(f'{x:+.1f}' for x in e)}]"
            iou = [f(p[t]["iou"]) for p in pf.values()]
            row[f"{lab}: IoU"] = np.nan if np.all(np.isnan(iou)) else round(float(np.nanmean(iou)), 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("task")


def mean_errors(runs, tasks):
    """The mean coverage error (pp) over the runs, for each task."""
    pf = per_frame(runs)
    return {t: float(np.mean([float(p[t]["cov_err"]) for p in pf.values()])) for t in tasks}


def baseline_summary(car_table, graf_scores, e2e_table):
    """One summary table for the baseline on val: Model 1, Model 2 (mean ± sd over its seeds) and both together.

    car_table  : analysis.car_val_table(...) for the car model
    graf_scores: {run: summary} for the graffiti seeds (experiments.score). Dice comes from their scored snapshots,
                 boundary F1 from each run's metrics.json (logged during training, against its own labels).
    e2e_table  : e2e.e2e_summary(...) over the same graffiti runs"""
    from .runs import load_run
    m2 = {n: {**load_run(n)["metrics"], **s} for n, s in graf_scores.items()}
    for n, r in m2.items():  # Dice comes from the scored snapshot so it uses the same labels as IoU and coverage
        pf = list(csv.DictReader(open(graf_scores[n]["dir"] / "per_frame.csv")))
        tp, fp, fn = (sum(int(x[k]) for x in pf) for k in ("tp", "fp", "fn"))
        r["dice_pooled"] = 2 * tp / (2 * tp + fp + fn)
    ms = lambda key, fmt="{:.3f}": _mean_sd([r[key] for r in m2.values()], fmt)
    e2e_mae = e2e_table["MAE pp"].to_numpy()
    e2e_bias = e2e_table["bias pp"].to_numpy()
    car = car_table
    n = len(graf_scores)
    rows = [
        ("IoU (mean over frames)", f"{car.iou.mean():.4f}", ms("mean_iou_frames_with_graffiti") + " (frames with graffiti)", ""),
        ("IoU (pooled over val)", "", ms("pooled_iou", "{:.4f}"), ""),
        ("Dice", f"{car.dice.mean():.4f}", ms("dice_pooled", "{:.4f}") + " (pooled)", ""),
        ("Boundary F1 @ 3 px", f"{car.bf1_3.mean():.3f}", ms("val_bf1_3") + " (training labels)", ""),
        ("Car area error, mean |%|", f"{car.area_err_pct.abs().mean():.2f}", "", ""),
        ("Coverage MAE (pp)", "", ms("coverage_mae_pp") + " (GT car)", _mean_sd(e2e_mae, "{:.3f}")),
        ("Coverage bias (pp)", "", ms("coverage_bias_pp", "{:+.3f}"), _mean_sd(e2e_bias, "{:+.3f}")),
        ("Worst frame (pp)", "", ms("max_abs_cov_err_pp", "{:.2f}"), _mean_sd(e2e_table["worst pp"].to_numpy(), "{:.2f}")),
    ]
    return pd.DataFrame([dict(zip(["metric", "Model 1: car", f"Model 2: graffiti ({n} seeds)", f"End to end ({n} seeds)"], r))
                         for r in rows]).set_index("metric")


def learning_curve_table(curve):
    """The learning curve as a table. curve: {number of train frames: {run: summary}}. One row per training-set size,
    with the mean ± sd of each metric over its seeds."""
    rows = []
    for n, runs in sorted(curve.items()):
        row = {"train frames": n, "runs": len(runs)}
        for k, h, fmt in SUMMARY_COLS:
            row[h] = _mean_sd([s[k] for s in runs.values()], fmt)
        rows.append(row)
    return pd.DataFrame(rows).set_index("train frames")
