"""Model 1 across label versions: do cleaner car labels make a better car model?

Each group is the runs trained on one label version (3 seeds each: experiments/car_v1.py, car_v2.py, car_v3.py).
Every run predicts the val frames once, and that prediction is scored against every label version. That gives one
table that judges all the models on the same labels (the newest, `ref`), and another that judges each on its own.

    python -m graffiti car-compare car_v1 car_v2 car_v3               # Model 1 on v1 / v2 / v3, 3 seeds each
    python -m graffiti car-compare --runs v1=car_r34_v1_s124 v2=car_r34_v2_s124 --out results/car_one_seed

Writes per_frame.csv, the tables as CSV, report.md, and overlays of the worst frames for the reference group's first
run.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, paths
from .analysis import edge_offsets, save_worst_frames
from .metrics import area_error_pct, boundary_f1, coverage_pct, dice, iou, welch_t

THRESHOLD = 0.5
# The metrics in each table, as (per-frame column, title, format, how to combine frames)
METRICS = [("iou", "IoU (mean over frames)", "{:.4f}", "mean"), ("dice", "Dice", "{:.4f}", "mean"),
           ("bf1_3", "Boundary F1 @ 3 px", "{:.3f}", "mean"), ("bf1_6", "Boundary F1 @ 6 px", "{:.3f}", "mean"),
           ("abs_area_err_pct", "|area error| %", "{:.3f}", "mean"), ("area_err_pct", "area bias %", "{:+.3f}", "mean"),
           ("abs_area_err_pct", "worst |area error| %", "{:.2f}", "max"),
           ("abs_cov_err_pp", "coverage error from Model 1, MAE pp", "{:.3f}", "mean"),
           ("cov_err_pp", "coverage error from Model 1, bias pp", "{:+.3f}", "mean"),
           ("abs_cov_err_pp", "coverage error from Model 1, worst pp", "{:.2f}", "max")]
SUBSET_METRICS = [m for m in METRICS if m[3] == "mean" and m[0] in ("iou", "bf1_3", "abs_area_err_pct", "abs_cov_err_pp")]


def _gt(version, stems_):
    """The labeled car and graffiti masks of one label version: {stem: (car, graffiti)}."""
    with data.use_labels(version):
        return {s: (data.load_mask(s, "train_car"), data.load_mask(s, "graffiti")) for s in stems_}


def score_runs(groups, versions, split="val"):
    """Predict with each run once and score the prediction against each label version in `versions`.
    groups: {group: [run, ...]}. Returns one row per (run, label version, frame)."""
    from .car import load_car_model, predict_car_prob
    stems_ = data.stems(split)
    gts = {v: _gt(v, stems_) for v in versions}
    rows = []
    for g, runs in groups.items():
        for run in runs:
            t0 = time.time()
            model = load_car_model(run)
            for s in stems_:
                pred = predict_car_prob(model, data.load_image(s)) > THRESHOLD
                for v, gt in gts.items():
                    car, graf = gt[s]
                    top, bot = edge_offsets(pred, car)
                    cov_err = coverage_pct(graf, pred) - coverage_pct(graf, car)
                    rows.append({"group": g, "run": run, "labels": v, "stem": s, "ls_task_id": data.ls_task_id(s),
                                 "iou": iou(pred, car), "dice": dice(pred, car), "bf1_3": boundary_f1(pred, car, 3),
                                 "bf1_6": boundary_f1(pred, car, 6), "area_err_pct": area_error_pct(pred, car),
                                 "top_px": top, "bottom_px": bot, "cov_err_pp": cov_err})
            del model
            print(f"{run}: {len(stems_)} {split} frames scored against {', '.join(versions)} in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["abs_area_err_pct"] = df.area_err_pct.abs()
    df["abs_cov_err_pp"] = df.cov_err_pp.abs()
    return df


def changed_frames(a, b, split="val", min_px=1):
    """The frames whose car mask changed between label versions a and b."""
    stems_ = data.stems(split)
    ga, gb = _gt(a, stems_), _gt(b, stems_)
    return [s for s in stems_ if (ga[s][0] != gb[s][0]).sum() >= min_px]


def _per_run(df, metrics):
    """One row per run, with each metric combined over its frames."""
    out = {}
    for run, d in df.groupby("run", sort=False):
        out[run] = {title: getattr(d[col], agg)() for col, title, _, agg in metrics}
        out[run]["group"] = d.group.iloc[0]
    return pd.DataFrame(out).T


def _fmt(v, fmt):
    v = np.asarray(v, float)
    return fmt.format(v.mean()) + (" ± " + fmt.replace("+", "").format(v.std(ddof=1)) if len(v) > 1 else "")


def group_table(df, metrics, ref_group):
    """One row per metric, with the mean ± sd over each group's runs, then the change and Welch's t of `ref_group`
    against each of the others."""
    per_run = _per_run(df, metrics)
    groups = list(dict.fromkeys(df.group))
    rows = []
    for _, title, fmt, _ in metrics:
        row = {"metric": title}
        vals = {g: per_run.loc[per_run.group == g, title].astype(float).to_numpy() for g in groups}
        for g in groups:
            row[f"{g} (n={len(vals[g])})"] = _fmt(vals[g], fmt)
        for g in groups:
            if g == ref_group:
                continue
            a, b = vals[g], vals[ref_group]
            row[f"{ref_group} − {g}"] = round(float(b.mean() - a.mean()), 4)
            row[f"t ({ref_group} vs {g})"] = round(float(welch_t(a, b)), 1) if len(a) > 1 and len(b) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric")


def per_frame_table(df, stems_):
    """Per frame, each group's area error and edge offsets, averaged over its runs."""
    d = df[df.stem.isin(stems_)]
    t = d.groupby(["stem", "ls_task_id", "group"], sort=False)[["area_err_pct", "top_px", "bottom_px", "iou"]].mean()
    t = t.unstack("group")
    t.columns = [f"{g}: {c}" for c, g in t.columns]
    return t.round(3)


def md_table(df):
    """A DataFrame as a Markdown table, without needing the tabulate package."""
    df = df.reset_index()
    cells = [[str(c) for c in df.columns]] + [["" if (isinstance(x, float) and np.isnan(x)) else
                                              (f"{x:.4g}" if isinstance(x, float) else str(x)) for x in r] for r in df.to_numpy()]
    lines = ["| " + " | ".join(cells[0]) + " |", "|" + "|".join("---" for _ in cells[0]) + "|"]
    esc = lambda r: [c.replace("|", "\\|") for c in r]  # escape pipes, or "|area error|" would split the cell
    lines[0] = "| " + " | ".join(esc(cells[0])) + " |"
    lines += ["| " + " | ".join(esc(r)) + " |" for r in cells[1:]]
    return "\n".join(lines)


def _verdict(t1, ref, groups):
    """A one-line summary per group for the report: the key changes and how strong the evidence is."""
    out = []
    for g in groups:
        if g == ref:
            continue
        parts = []
        for metric in ("IoU (mean over frames)", "Boundary F1 @ 3 px", "coverage error from Model 1, MAE pp"):
            ch, t = t1.loc[metric, f"{ref} − {g}"], t1.loc[metric, f"t ({ref} vs {g})"]
            strength = ("no t: one run per group" if np.isnan(t) else "clear" if abs(t) >= 3 else
                        "suggestive" if abs(t) >= 1.5 else "within seed noise")
            parts.append(f"{metric} {ch:+.4f} ({'' if np.isnan(t) else f't = {t:.1f}, '}{strength})")
        out.append(f"- **{ref} vs {g}:** " + "; ".join(parts))
    return "\n".join(out)


def compare(groups, ref=None, out_dir=None, versions=None, n_worst=8):
    """Compare car models trained on different label versions, write the report to out_dir and return the tables.
    groups: {label version ("v1", ...): [runs]}. ref: the labels every model is judged on (default: the last group)."""
    gnames = list(groups)
    ref = ref or gnames[-1]
    versions = versions or list(dict.fromkeys(gnames + [ref]))
    out_dir = Path(out_dir or paths.ROOT / "results" / "car_labels")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = score_runs(groups, versions)
    df.to_csv(out_dir / "per_frame.csv", index=False)
    on_ref = df[df.labels == ref]
    own = df[df.group == df.labels]
    prev = gnames[gnames.index(ref) - 1] if gnames.index(ref) > 0 else None
    relabeled = changed_frames(prev, ref) if prev else []
    tables = {f"1. All val, against the {ref} labels": group_table(on_ref, METRICS, ref),
              "2. All val, each model against the labels it trained on": group_table(own, METRICS, ref)}
    if relabeled:
        tables[f"3a. Val frames whose car mask changed {prev} → {ref} ({len(relabeled)}), {ref} labels"] = \
            group_table(on_ref[on_ref.stem.isin(relabeled)], SUBSET_METRICS, ref)
        rest = [s for s in data.stems("val") if s not in relabeled]
        tables[f"3b. Val frames unchanged {prev} → {ref} ({len(rest)}), {ref} labels"] = \
            group_table(on_ref[on_ref.stem.isin(rest)], SUBSET_METRICS, ref)
        tables[f"4. Per frame, changed frames, {ref} labels (mean over seeds)"] = per_frame_table(on_ref, relabeled)
    slugs = {"1": "all_val_ref_labels", "2": "all_val_own_labels", "3a": "changed_frames", "3b": "unchanged_frames",
             "4": "changed_frames_per_frame"}
    for title, t in tables.items():
        t.to_csv(out_dir / f"table{title.split('.')[0]}_{slugs[title.split('.')[0]]}.csv")

    first = groups[ref][0]
    from .analysis import car_val_table, predict_car_val
    preds = predict_car_val(first, labels=ref)
    save_worst_frames((preds, car_val_table(preds, THRESHOLD)), out_dir / f"worst_{first}", n_worst)
    del preds

    from .runs import load_run
    env = load_run(first)["config"].get("env", {})
    lines = [f"# Model 1 across label versions ({', '.join(gnames)})", "",
             f"Do cleaner car labels make a better car model? Same model and settings (U-Net ResNet-34, CarConfig "
             f"defaults), trained on each label version. Val split ({len(data.stems('val'))} frames), threshold "
             f"{THRESHOLD}. Mean ± sd over seeds; t = Welch t of {ref} vs the other group (|t| ≳ 3 clear, 1.5–3 suggestive).",
             "", "Runs: " + "; ".join(f"**{g}** ({paths.LABEL_VERSIONS.get(g, g)}): {', '.join(r)}" for g, r in groups.items()),
             "", f"Trained on: {env.get('device', '?')}, torch {env.get('torch', '?')}.", "",
             "## Verdict", "", _verdict(tables[next(iter(tables))], ref, gnames), "",
             f"Table 1 judges every model on the {ref} labels, which favors the {ref} model (it learned that convention). "
             "Table 2 judges each on its own labels: if the newer labels are more consistent, its model should also "
             "score higher there. The coverage rows are |G ∩ C| / |C| with the true graffiti mask and the predicted car, "
             "minus the same with the true car: the part of the coverage error that comes from Model 1.", ""]
    if relabeled:
        lines += [f"Changed val frames {prev} → {ref}: " + ", ".join(f"{s} (task {data.ls_task_id(s)})" for s in relabeled), ""]
    for title, t in tables.items():
        lines += [f"## {title}", "", md_table(t), ""]
    lines += [f"Worst frames of `{first}` on the {ref} labels: `worst_{first}/` (green = agree, red = predicted "
              "only, blue = labeled only)."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    (out_dir / "groups.json").write_text(json.dumps({"ref": ref, "groups": groups, "versions": versions}, indent=1))
    print(f"report -> {out_dir / 'report.md'}")
    return tables
