"""Figures. Each function takes data that's already been computed (mostly by graffiti.analysis and graffiti.e2e) and
returns a matplotlib Figure. Nothing here trains or predicts. `save(fig, name)` writes a figure to figures/<name>.png.
"""
import numpy as np

from . import data, paths
from .compare import SUMMARY_COLS


def _plt():
    import matplotlib.pyplot as plt  # imported on first use, so importing graffiti doesn't need a plotting backend
    return plt


def save(fig, name, dpi=150):
    """Write a figure to figures/<name>.png and return the path."""
    paths.FIGURES.mkdir(exist_ok=True)
    p = paths.FIGURES / f"{name}.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    return p


def _clean(ax):
    """A light grid and no top or right spines."""
    ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- The dataset
def split_coverage(rows=None):
    """How coverage is distributed in each split: histogram, cumulative distribution and box plot."""
    plt = _plt()
    rows = data.splits() if rows is None else rows
    covs = {sp: np.array([r["coverage_pct"] for r in rows if r["split"] == sp]) for sp in data.SPLIT_NAMES}
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 4))
    bins = np.linspace(0, max(c.max() for c in covs.values()), 25)
    for sp, c in covs.items():
        ax0.hist(c, bins=bins, density=True, histtype="step", lw=2, label=f"{sp} (n={len(c)})")
        ax1.plot(np.sort(c), np.linspace(0, 1, len(c)), lw=2, label=sp)
    ax0.set(title="Coverage histogram (density)", xlabel="coverage %"); ax0.legend()
    ax1.set(title="Coverage ECDF", xlabel="coverage %", ylabel="fraction of frames"); ax1.legend()
    ax2.boxplot(list(covs.values()), tick_labels=list(covs)); ax2.set(title="Coverage per split", ylabel="coverage %")
    fig.tight_layout()
    return fig


def frame_sizes(sizes):
    """Frame sizes by split, aspect ratios and megapixels. sizes comes from analysis.frame_sizes()."""
    plt = _plt()
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 4.5))
    for sp, g in sizes.groupby("split"):
        ax0.scatter(g.w, g.h, s=12, alpha=0.7, label=sp)
    ax0.set(title="Frame size", xlabel="width px", ylabel="height px"); ax0.legend()
    ax1.hist(sizes.w / sizes.h, bins=30); ax1.set(title="Aspect ratio (W/H)", xlabel="W/H")
    ax2.hist(sizes.h * sizes.w / 1e6, bins=30); ax2.set(title="Megapixels per frame", xlabel="MP")
    fig.tight_layout()
    return fig


CLASS_COLORS = {"train_car": (0, 120, 255), "graffiti": (255, 40, 40), "marking": (40, 220, 40)}  # RGB


def labels(stems_):
    """A look at the labels. For each frame: the image, every class overlaid, and a coverage view (car in blue,
    graffiti on the car in red, everything else dimmed)."""
    plt = _plt()
    fig, axes = plt.subplots(len(stems_), 3, figsize=(24, 4.5 * len(stems_)), squeeze=False)
    for row, s in zip(axes, stems_):
        img = data.load_image(s)
        m = data.load_masks(s, shape=img.shape[:2])
        ov = img.copy()
        for c, color in CLASS_COLORS.items():
            ov[m[c]] = (0.5 * ov[m[c]] + 0.5 * np.array(color)).astype(np.uint8)
        car, graf = m["train_car"], m["graffiti"]
        cov = (graf & car).sum() / max(car.sum(), 1)
        view = (img * 0.25).astype(np.uint8)
        view[car] = (0.6 * img[car] + 0.4 * np.array(CLASS_COLORS["train_car"])).astype(np.uint8)
        view[graf & car] = (0.4 * img[graf & car] + 0.6 * np.array(CLASS_COLORS["graffiti"])).astype(np.uint8)
        row[0].imshow(img); row[0].set_title(f"{data.frame_ids(s)} [{data.split_of(s)}]")
        row[1].imshow(ov); row[1].set_title("blue=car  red=graffiti  green=marking")
        row[2].imshow(view); row[2].set_title(f"coverage view: {cov:.1%} of car is graffiti")
        for a in row:
            a.axis("off")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- Models 1 and 2 on val
def car_threshold(sweep, chosen):
    """The car model's threshold sweep: IoU and area error at each threshold. sweep comes from
    analysis.threshold_sweep(..., car_sweep_scores, ...)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.5))
    ax[0].plot(sweep.index, sweep.iou, "o-", label="mean IoU"); ax[0].plot(sweep.index, sweep.iou_pooled, "s--", label="pooled IoU")
    ax[0].axvline(chosen, color="gray", ls=":"); ax[0].set(xlabel="threshold", title="Val IoU"); ax[0].legend()
    ax[1].plot(sweep.index, sweep.area_abs, "o-", label="mean |area error|")
    ax[1].plot(sweep.index, sweep.area_signed, "s--", label="mean signed area error")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(chosen, color="gray", ls=":")
    ax[1].set(xlabel="threshold", ylabel="%", title="Car area error (+ = car too big, coverage biased low)"); ax[1].legend()
    fig.tight_layout()
    return fig


def car_area_errors(table):
    """The car model's area error on each val frame. table comes from analysis.car_val_table(...)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.5))
    ax[0].bar(range(len(table)), table.area_err_pct.abs())
    ax[0].set(title="|car-area error| per val frame (sorted)", xlabel="frame rank", ylabel="%")
    ax[1].hist(table.area_err_pct, bins=20); ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set(title="Signed car-area error per frame", xlabel="% (+ = car too big)")
    fig.tight_layout()
    return fig


def graffiti_threshold(sweep, chosen, table):
    """The graffiti model's threshold sweep, plus predicted against labeled coverage per car. sweep comes from
    analysis.threshold_sweep(..., graffiti_sweep_scores, ...), table from analysis.graffiti_val_table(...)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    ax[0].plot(sweep.index, sweep.iou_pooled, "o-"); ax[0].axvline(chosen, color="gray", ls=":")
    ax[0].set(xlabel="threshold", title="Val pooled graffiti IoU")
    ax[1].plot(sweep.index, sweep.cov_mae, "o-", label="coverage MAE"); ax[1].plot(sweep.index, sweep.cov_bias, "s--", label="coverage bias")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(chosen, color="gray", ls=":")
    ax[1].set(xlabel="threshold", ylabel="pp", title="Coverage error (GT car mask)"); ax[1].legend()
    lim = max(table.gt_cov.max(), table.pred_cov.max()) * 1.05
    ax[2].scatter(table.gt_cov, table.pred_cov, s=18); ax[2].plot([0, lim], [0, lim], "k:", lw=1)
    for s, r in table.head(6).iterrows():
        ax[2].annotate(s, (r.gt_cov, r.pred_cov), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax[2].set(xlabel="GT coverage %", ylabel="predicted coverage %", title="Val coverage per car (GT car mask)", xlim=(0, lim), ylim=(0, lim))
    fig.tight_layout()
    return fig


def worst_frames(shown, titles):
    """The worst frames, each as the whole frame with a box around its densest errors and a zoom on that box.
    shown comes from analysis.save_worst_frames(...); titles is {stem: title}."""
    plt = _plt()
    fig, axes = plt.subplots(len(shown), 2, figsize=(18, 4.2 * len(shown)), gridspec_kw={"width_ratios": [3, 1]}, squeeze=False)
    for (a, z), (rank, s, full, zoom) in zip(axes, shown):
        a.imshow(full); a.axis("off"); a.set_title(f"#{rank}  {titles.get(s, data.frame_ids(s))}", loc="left", fontsize=10)
        z.imshow(zoom, interpolation="nearest"); z.axis("off"); z.set_title("zoom: densest errors (box)")
    fig.tight_layout()
    return fig


def task_figure(stats, full, zoom):
    """One frame up close, with its scores in the title. The arguments come from analysis.inspect_task(...)."""
    plt = _plt()
    fig, (a, z) = plt.subplots(1, 2, figsize=(18, 4.6), gridspec_kw={"width_ratios": [3, 1]})
    iou_txt = "n/a (no graffiti labeled)" if np.isnan(stats["iou"]) else f"{stats['iou']:.3f}"
    mk = "" if np.isnan(stats["marking_fp_pct"]) else f"  |  marking FP {stats['marking_fp_pct']:.1f}%"
    a.imshow(full); a.axis("off")
    a.set_title(f"{data.frame_ids(stats['stem'])}  [{stats['split']}]  |  coverage {stats['gt_cov']:.2f}% labeled -> "
                f"{stats['pred_cov']:.2f}% predicted ({stats['cov_err']:+.2f} pp)  |  IoU {iou_txt}{mk}  |  "
                f"{stats['run']} @ t={stats['threshold']}\n"
                "green = correct, red = false graffiti, blue = missed graffiti, yellow = marking outline, white = car outline",
                loc="left")
    z.imshow(zoom, interpolation="nearest"); z.axis("off"); z.set_title("zoom: densest errors (magenta box)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- comparisons
def learning_curve(curve):
    """Pooled IoU and coverage MAE against the number of training frames, with every run as a dot and the mean as a
    line. curve is {number of train frames: {run: summary}}."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    xs = sorted(curve)
    for ax, (k, title) in zip(axes, [("pooled_iou", "Val pooled IoU (higher is better)"),
                                     ("coverage_mae_pp", "Val coverage MAE, pp (lower is better)")]):
        for n in xs:
            ax.scatter([n] * len(curve[n]), [s[k] for s in curve[n].values()], color="0.6", s=18, zorder=2)
        means = [np.mean([s[k] for s in curve[n].values()]) for n in xs]
        sds = [np.std([s[k] for s in curve[n].values()], ddof=1) if len(curve[n]) > 1 else 0 for n in xs]
        ax.errorbar(xs, means, yerr=sds, fmt="o-", color="C0", lw=2, capsize=4, zorder=3, label="mean (± sd where several seeds)")
        ax.set(xlabel="train frames", title=title); _clean(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def seed_comparison(groups, metrics=("pooled_iou", "coverage_mae_pp")):
    """Several configs side by side: each run as a dot and each config's mean ± sd, one panel per metric.
    groups is {label: {run: summary}}."""
    plt = _plt()
    names = {k: h for k, h, _ in SUMMARY_COLS}
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 3.8), squeeze=False)
    for ax, k in zip(axes[0], metrics):
        for i, (lab, runs) in enumerate(groups.items()):
            v = np.array([s[k] for s in runs.values()])
            ax.scatter([i] * len(v), v, color="0.6", s=20, zorder=2)
            ax.errorbar([i], [v.mean()], yerr=[v.std(ddof=1) if len(v) > 1 else 0], fmt="o", color="C0", capsize=5, ms=7, zorder=3)
        ax.set_xticks(range(len(groups)), list(groups), rotation=20, ha="right"); ax.set_title(names.get(k, k)); _clean(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- End to end
def e2e_coverage(rows, title=""):
    """Predicted against labeled coverage, and the error on each car. rows comes from e2e.e2e_rows(...)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    gt, pr, err = rows.gt_cov.to_numpy(), rows.pred_cov.to_numpy(), rows.cov_err.to_numpy()
    lim = max(gt.max(), pr.max()) * 1.05
    axes[0].plot([0, lim], [0, lim], color="0.6", lw=1, zorder=1)
    axes[0].scatter(gt, pr, s=28, color="C0", alpha=0.85, zorder=2, linewidths=0)
    axes[0].set(xlim=(0, lim), ylim=(0, lim), aspect="equal", xlabel="labeled coverage (%)", ylabel="predicted coverage (%)",
                title=f"Predicted vs. labeled coverage (MAE {np.abs(err).mean():.2f} pp)")
    axes[1].axhline(0, color="0.6", lw=1, zorder=1)
    axes[1].scatter(gt, err, s=28, color="C0", alpha=0.85, zorder=2, linewidths=0)
    for _, r in rows.reindex(rows.cov_err.abs().sort_values(ascending=False).index).head(4).iterrows():
        axes[1].annotate(f"task {r.ls_task_id}", (r.gt_cov, r.cov_err), textcoords="offset points", xytext=(6, 4), fontsize=8, color="0.3")
    axes[1].set(xlabel="labeled coverage (%)", ylabel="predicted − labeled (pp)", title="Coverage error per car")
    for a in axes:
        _clean(a)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def error_propagation(prop):
    """Where the coverage error comes from: the MAE for each combination of predicted and labeled masks, mean ± sd
    over the graffiti runs. prop comes from e2e.error_propagation(...)."""
    from .e2e import COMBOS
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    combos = COMBOS[1:]
    labels_ = [f"{c} car / {g} graffiti" for c, g in combos]
    v = [[np.abs(prop[r][c]).mean() for r in prop] for c in combos]
    means = [np.mean(x) for x in v]
    sds = [np.std(x, ddof=1) if len(x) > 1 else 0 for x in v]
    ax.barh(labels_, means, xerr=sds, height=0.5, color="C0", capsize=4)
    for y, m in enumerate(means):
        ax.annotate(f"{m:.2f} pp", (m, y), textcoords="offset points", xytext=(10, -3), fontsize=9, color="0.3")
    ax.invert_yaxis()
    ax.set(xlabel=f"coverage MAE on val (pp), mean ± sd over {len(prop)} Model 2 run(s)", title="Where coverage error comes from")
    ax.grid(axis="x", alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def boundary_sensitivity(shift, offset, shifts=None):
    """How coverage changes as the car outline grows or shrinks, with the car model's typical offset shaded.
    shift and offset come from e2e.boundary_sensitivity(...)."""
    from .e2e import SHIFTS_PX
    shifts = SHIFTS_PX if shifts is None else shifts
    plt = _plt()
    k_eq = np.abs(offset).mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    for row in shift:
        ax.plot(shifts, row, color="0.75", lw=0.6, zorder=1)
    ax.plot(shifts, shift.mean(0), "o-", color="C0", lw=2, ms=6, zorder=3, label="mean over val cars")
    ax.axhline(0, color="0.5", lw=0.8); ax.axvline(0, color="0.5", lw=0.8)
    ax.axvspan(-k_eq, k_eq, color="C0", alpha=0.08, zorder=0, label=f"Model 1's mean |offset| (±{k_eq:.1f} px)")
    ax.set(xlabel="car outline offset k (px; + = grown, − = shrunk)", ylabel="coverage shift (pp)",
           title="Coverage vs. car-boundary offset (GT graffiti; gray = single cars)")
    _clean(ax); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def threshold_seeds(per_run, chosen, base=0.5, title=""):
    """The threshold sweep over several seeds: each run faint, the mean in bold, and lines at the default and the
    chosen threshold. per_run comes from analysis.per_run_curves(frames)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    for k, (col, name) in enumerate((("pooled_iou", "Val pooled graffiti IoU"), ("cov_mae", "Coverage MAE (pp)"),
                                     ("cov_bias", "Coverage bias (pp, + = too much graffiti)"))):
        u = per_run[col].unstack("run")
        ax[k].plot(u.index, u.to_numpy(), color="C0", alpha=0.25, lw=1)
        ax[k].plot(u.index, u.mean(axis=1), "o-", color="C0", lw=2, label="mean over seeds")
        ax[k].axvline(base, color="k", lw=0.8, ls=":")
        if chosen != base:
            ax[k].axvline(chosen, color="C3", lw=1, ls="--", label=f"chosen {chosen}")
        if col == "cov_bias":
            ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set(xlabel="threshold", title=name); _clean(ax[k])
    ax[0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
