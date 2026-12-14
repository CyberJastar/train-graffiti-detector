"""Command line: python -m graffiti <command> ...

    prepare                          rebuild build/ from datasets/ (after downloading or relabeling)
    list [--pairs] [EXP ...]         experiments and which of their seeds are trained (EXP: e.g. sweep/sched60)
    fetch-data [--revision R]        download datasets/ from the Hugging Face dataset (paths.HF_DATASET)
    train EXP [--seed S ...]         train an experiment's seeds that aren't saved yet (EXP = a file in experiments/)
    score EXP|RUN ...                score Model 2 runs on val and print the summary table
    compare BASE NEW [--autoracks] [--logos] [--labels V] [--out DIR]   compare two experiments seed by seed (Welch t)
    ensemble-compare BASE NEW [--out DIR]   compare two experiments' 5-model ensembles (bootstrap CI over frames)
    car-compare [EXP ... | --runs v1=RUN,RUN ...]   compare Model 1 across label versions (results/car_labels/)
    learning-curve [--out DIR]       Model 2 learning curve table and figure
    pipeline [--train ...]           a quick end-to-end check: prepare, train what's missing, score, end-to-end figures
"""
import argparse
import re
import sys


def _experiments(names):
    from . import experiments
    out = []
    for n in names:
        out += experiments.load(n)
    return out


def cmd_prepare(args):
    from .prepare import prepare
    prepare()


def cmd_list(args):
    from . import experiments
    from .runs import run_done
    files = {f: experiments.load(f) for f in args.experiment} if args.experiment else experiments.all_experiments()
    if args.pairs:  # one line per run, "<experiment file> <experiment name> <seed>", which the hpc/ jobs read
        for fname, exps in files.items():
            for e in exps:
                for s in e.seeds:
                    print(fname, e.name, s)
        return
    for fname, exps in files.items():
        for e in exps:
            status = " ".join(f"{e.run_name(s)}{'✓' if run_done(e.run_name(s)) else '·'}" for s in e.seeds)
            print(f"{fname:<16} {e.model:<8} {' + '.join(e.train):<28} {status}")
    print("✓ trained   · not trained")


def cmd_fetch_data(args):
    from huggingface_hub import snapshot_download
    from . import paths
    path = snapshot_download(repo_id=args.repo or paths.HF_DATASET, repo_type="dataset", revision=args.revision,
                             local_dir=paths.DATASETS)
    print(f"{args.repo or paths.HF_DATASET} @ {args.revision or 'main'} -> {path}")


def cmd_train(args):
    from . import experiments
    for e in _experiments(args.experiment):
        if args.name and e.name not in args.name:
            continue
        if args.seed and not set(args.seed) & set(e.seeds) and not args.any_seed:
            print(f"{e.name}: seed(s) {args.seed} not in its seeds {e.seeds}; skipped (use --any-seed to force)")
            continue
        experiments.train(e, seeds=args.seed or None, log_every=args.log_every)


def cmd_score(args):
    from . import experiments
    from .compare import show, summary_table
    from .contact import score_run
    from .runs import run_done
    scores = {}
    for name in args.names:
        if run_done(name):
            scores[name] = score_run(name)
        else:
            for e in experiments.load(name):
                scores.update(experiments.score(e))
    show(summary_table(scores, stats=len(scores) > 1))


# Val frames that comparisons break out separately, by Label Studio task ID. They're diagnostics, never used to choose.
# All 12 autoracks in val, the car type the models struggle with most (identified by eye):
AUTORACK_VAL_TASKS = [189, 191, 195, 206, 210, 215, 223, 231, 238, 249, 253, 261]
# Logos the model mistakes for graffiti (412 diamond placard, 414 Cryo-Trans snowflake), and styled lettering high on
# the car that it misses (240 GATX). Task 189 also has logos (CSX/TTX), but it's an autorack, so it's in that list.
LOGO_VAL_TASKS = [240, 412, 414]
# Frame 018 (task 180) has outline-only pieces on a blue gondola, and seeds disagree on it by up to ±20 pp. Every
# comparison also shows the results without it, to see how much this one frame moves them.
FRAME_018 = {"018": [180]}


def cmd_compare(args):
    from pathlib import Path
    from . import experiments, paths
    from .carcompare import md_table
    from .compare import best_last_table, compare_runs, show
    labels = args.labels or "experiment"  # by default, each side is scored against the labels it trained on
    base, new = {}, {}
    for e in experiments.load(args.base):
        base.update(experiments.score(e, labels=labels))
    for e in experiments.load(args.new):
        new.update(experiments.score(e, labels=labels))
    subsets = {}
    if args.autoracks:
        subsets["Autoracks"] = AUTORACK_VAL_TASKS
    if args.logos:
        subsets["Logos and high lettering"] = LOGO_VAL_TASKS
    tables = compare_runs(base, new, subsets=subsets or None, label_base=args.base, label_new=args.new, without=FRAME_018)
    tables[f"Best vs last epoch: {args.new}"] = best_last_table(new)
    show(tables)
    out = Path(args.out) if args.out else paths.FIGURES / "tables"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"compare_{Path(args.base).name}_vs_{Path(args.new).name}"  # sweep/base5 -> base5
    for title, df in tables.items():
        slug = re.sub(r"[^a-z0-9]+", "_", title.split(" (")[0].split(":")[0].lower()).strip("_")
        df.to_csv(out / f"{stem}_{slug}.csv")
    on = f"the {args.labels} labels" if args.labels else "the labels each was trained on"
    md = [f"### {args.base} vs {args.new}", "", f"Model 2 on val, scored against {on}; mean ± sd over seeds, "
          "change and Welch t (|t| ≳ 3 clear, 1.5–3 suggestive).", ""]
    for title, df in tables.items():
        md += [f"**{title}**", "", md_table(df), ""]
    (out / f"{stem}.md").write_text("\n".join(md))
    print(f"tables -> {out}/")


def cmd_learning_curve(args):
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    from . import experiments, paths, plots
    from .carcompare import md_table
    from .compare import learning_curve_table, show
    from .data import resolve
    curve = {}
    for e in experiments.load("learning_curve") + experiments.load(args.full):
        curve[len(resolve(e.train))] = experiments.score(e)
    t = learning_curve_table(curve)
    show(t)
    out = Path(args.out) if args.out else paths.FIGURES / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "learning_curve.csv")
    fig = plots.learning_curve(curve)
    fig.savefig(out / "learning_curve.png", dpi=150, bbox_inches="tight")
    (out / "learning_curve.md").write_text("### Learning curve (Model 2, v1 labels)\n\nMean ± sd over seeds per training-set "
                                           "size; 100% = " + args.full + ".\n\n" + md_table(t) + "\n")
    print(f"learning curve -> {out}/")


def cmd_car_compare(args):
    from . import experiments
    from .carcompare import compare
    from .compare import show
    from .data import label_name
    groups = {}
    for spec in args.runs or []:
        g, runs = spec.split("=", 1)
        groups[g] = runs.split(",")
    for f in args.experiment or []:
        for e in experiments.load(f):
            groups[label_name(e.labels)] = e.runs
    if not groups:
        raise SystemExit("give experiment files (car_v1 car_v2 car_v3) or --runs v1=RUN[,RUN...] v2=...")
    show(compare(groups, ref=args.ref, out_dir=args.out))


def cmd_pipeline(args):
    """A quick end-to-end check: data, the baseline models, their val scores and the end-to-end figures. Only trains
    what's missing. main.ipynb is the full version."""
    from . import analysis, e2e, experiments, paths, plots
    from .compare import learning_curve_table, show, summary_table
    from .prepare import prepare
    import matplotlib
    matplotlib.use("Agg")

    print("== 1. data"); prepare(); print(analysis.check_dataset()); show(analysis.split_summary())
    print("== 2. training")
    names = args.train or ["car_v1", "graffiti_v1"]
    for n in names:
        for e in experiments.load(n):
            experiments.train(e)
    print("== 3. Model 2 scores on val")
    base = experiments.score(experiments.load(args.graffiti)[0])
    show(summary_table(base, stats=True))
    if "learning_curve" in names:
        from .data import resolve
        curve = {}
        for e in experiments.load("learning_curve"):
            curve[len(resolve(e.train))] = experiments.score(e)
        curve[len(resolve(("main:train",)))] = base
        show(learning_curve_table(curve)); plots.save(plots.learning_curve(curve), "model2_learning_curve")
    print("== 4. end to end")
    car_run = experiments.load(args.car)[0].runs[0]
    preds = e2e.predict_split(car_run, list(base))
    main = list(base)[0]
    show(e2e.e2e_summary(preds, list(base)))
    plots.save(plots.e2e_coverage(e2e.e2e_rows(preds, main), f"End-to-end coverage on val: {car_run} + {main}"), "e2e_coverage_val")
    prop = e2e.error_propagation(preds, list(base))
    show(e2e.propagation_table(prop, main)); plots.save(plots.error_propagation(prop), "error_propagation_val")
    shift, offset = e2e.boundary_sensitivity(preds)
    show(e2e.sensitivity_table(shift)); plots.save(plots.boundary_sensitivity(shift, offset), "boundary_sensitivity_val")
    print(f"figures -> {paths.FIGURES}/")


def cmd_ensemble_compare(args):
    """Compare two experiments as ensembles: each one's seeds predict val and their probabilities are averaged.
    Predicting is the slow part, so the per-frame results are cached in OUT/ensemble_<experiment name>.csv."""
    from pathlib import Path
    from . import analysis, experiments, paths
    from .carcompare import md_table
    out = Path(args.out) if args.out else paths.ROOT / "results" / "ensemble"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in (args.base, args.new):
        e = experiments.load(name)[0]
        frames.append(analysis.ensemble_frames(e.runs, labels=e.labels, cache=out / f"ensemble_{e.name}.csv"))
    subsets = {"Autoracks": AUTORACK_VAL_TASKS, "Logos and high lettering": LOGO_VAL_TASKS}
    tab = analysis.ensemble_compare(*frames, subsets=subsets)
    tab.loc["All val without 018"] = analysis.ensemble_compare(*frames, without=FRAME_018["018"]).iloc[0]
    print(tab.round(4).to_string())
    stem = f"ensemble_{Path(args.base).name}_vs_{Path(args.new).name}"
    md = [f"### Ensembles: {args.base} vs {args.new}", "",
          "Each side: its seeds' mean probability (one model), t = 0.5, val; 'single' = the mean single run. "
          "MAE ens change = mean per-frame change in |coverage error| (new − base), with its frame-bootstrap 95% CI.", "",
          md_table(tab.round(4)), ""]
    (out / f"{stem}.md").write_text("\n".join(md))
    print(f"table -> {out}/{stem}.md")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m graffiti", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    p = sub.add_parser("list"); p.add_argument("--pairs", action="store_true", help="one line per run: file, name, seed")
    p.add_argument("experiment", nargs="*", help="only these experiment files, e.g. sweep/sched60 (default: experiments/*.py)")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("fetch-data"); p.add_argument("--revision", default=None, help="tag/branch/commit (default: main)")
    p.add_argument("--repo", default=None, help="dataset repo id (default: paths.HF_DATASET)"); p.set_defaults(fn=cmd_fetch_data)
    p = sub.add_parser("train"); p.add_argument("experiment", nargs="+")
    p.add_argument("--name", nargs="*", help="only these experiments of the file(s), by name (e.g. car_r34_v3)")
    p.add_argument("--seed", type=int, nargs="*", help="only these seeds (default: all of the experiment's)")
    p.add_argument("--any-seed", action="store_true", help="allow a seed the experiment doesn't list")
    p.add_argument("--log-every", type=int, default=1); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("score"); p.add_argument("names", nargs="+", help="experiment files or run names"); p.set_defaults(fn=cmd_score)
    p = sub.add_parser("compare"); p.add_argument("base"); p.add_argument("new")
    p.add_argument("--autoracks", action="store_true", help="also compare the 12 val autoracks vs. the rest")
    p.add_argument("--logos", action="store_true", help="also compare the 3 val logo / high-lettering frames")
    p.add_argument("--labels", default=None, help="score both sides against this label version (default: each its own)")
    p.add_argument("--out", default=None, help="folder for the CSV + Markdown tables (default: figures/tables)")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("ensemble-compare"); p.add_argument("base"); p.add_argument("new")
    p.add_argument("--out", default=None, help="folder for the cache + Markdown table (default: results/ensemble)")
    p.set_defaults(fn=cmd_ensemble_compare)
    p = sub.add_parser("learning-curve"); p.add_argument("--full", default="graffiti_v1", help="the 100%% experiment")
    p.add_argument("--out", default=None, help="folder for the table and figure (default: figures/tables)")
    p.set_defaults(fn=cmd_learning_curve)
    p = sub.add_parser("car-compare"); p.add_argument("experiment", nargs="*", help="experiment files, e.g. car_v1 car_v2 car_v3")
    p.add_argument("--runs", nargs="*", help="groups as VERSION=RUN[,RUN...], e.g. v1=car_r34_v1_s124 v2=car_r34_v2_s124")
    p.add_argument("--ref", default=None, help="label version everything is judged on (default: the last group)")
    p.add_argument("--out", default=None, help="output folder (default: results/car_labels)")
    p.set_defaults(fn=cmd_car_compare)
    p = sub.add_parser("pipeline"); p.add_argument("--train", nargs="*", help="experiments to train if missing (default: car_v1 graffiti_v1)")
    p.add_argument("--car", default="car_v1", help="Model 1 experiment for the end-to-end numbers")
    p.add_argument("--graffiti", default="graffiti_v1", help="Model 2 experiment for the scores and end-to-end numbers")
    p.set_defaults(fn=cmd_pipeline)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
