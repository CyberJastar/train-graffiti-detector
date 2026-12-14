"""Checks that the code still matches the saved results. Run from the project root after `python -m graffiti prepare`:

    uv run pytest -q                 # fast checks (the ones about saved runs skip runs that aren't trained yet)
    uv run pytest -q --runslow       # + re-score the Model 2 baseline from its weights (~1 min on a GPU)
"""
import csv
import json

import pytest

from graffiti import data, experiments, paths
from graffiti.config import SEED, SEEDS, SWEEP_SEEDS, CarConfig, GraffitiConfig
from graffiti.runs import check_saved_config, run_done

# The baseline configs, apart from the seed. Every experiment changes something relative to these, so they must not
# drift.
FROZEN_GRAFFITI = {"encoder": "resnet34", "crop": [512, 512], "crops_per_frame": 4, "center_p": [0.4, 0.4, 0.2],
                   "batch_size": 8, "val_batch_size": 4, "lr": 0.0003, "weight_decay": 0.0001, "warmup_epochs": 3,
                   "epochs": 150, "stop_epoch": None, "patience": 25, "freeze_bn": False, "grad_clip": 1.0,
                   "num_workers": 4, "loss": "dice_bce", "threshold": 0.5, "off_car_margin": 20,
                   "select": "val_iou_pooled", "marking_head": False, "aug": "base"}
FROZEN_CAR = {"encoder": "resnet34", "batch_size": 4, "lr": 0.0003, "weight_decay": 0.0001, "warmup_epochs": 3,
              "epochs": 150, "stop_epoch": None, "patience": 25, "freeze_bn": False, "threshold": 0.5, "grad_clip": 1.0,
              "num_workers": 4}
BASELINE = "graf_r34_v1_s%d" % SEED


def test_default_configs_are_the_frozen_baselines():
    for cfg, frozen in ((GraffitiConfig(), FROZEN_GRAFFITI), (CarConfig(), FROZEN_CAR)):
        d = json.loads(json.dumps(cfg.to_dict()))
        assert d.pop("seed") == SEED and d == frozen


def test_every_experiment_uses_the_drawn_seeds():
    assert len(set(SEEDS)) == 3 and SEED == SEEDS[0]
    for name, exps in experiments.all_experiments().items():
        for e in exps:
            assert e.seeds == SEEDS and e.seed_suffix, f"{name}: {e.name} seeds {e.seeds}"
    names = [r for exps in experiments.all_experiments().values() for e in exps for r in e.runs]
    assert len(names) == len(set(names)), "two experiments share a run name"


def test_sweep_experiments_use_the_sweep_seeds():
    """experiments/sweep/: 5 seeds (the 3 drawn ones + 2 more), or the first n of them for a quick trial run,
    so every run still has a baseline run with the same seed. A run name may be shared with a main experiment only if
    everything that defines the run is the same (sweep/base5 reuses graffiti_v2's runs)."""
    assert SWEEP_SEEDS[:3] == SEEDS and len(set(SWEEP_SEEDS)) == 5
    main = {e.name: e for exps in experiments.all_experiments().values() for e in exps}
    sweep = experiments.sweep_experiments()
    assert "sweep/base5" in sweep
    names = []
    for fname, exps in sweep.items():
        for e in exps:
            assert e.seeds and tuple(e.seeds) == tuple(SWEEP_SEEDS[:len(e.seeds)]) and e.seed_suffix, f"{fname}: {e.name} seeds {e.seeds}"
            names += e.runs
            if e.name in main:
                m = main[e.name]
                assert (e.config, e.model, e.train, e.val, e.labels) == (m.config, m.model, m.train, m.val, m.labels), \
                    f"{fname}: run name {e.name} is also {m.name} in experiments/, but trained differently"
    assert len(names) == len(set(names)), "two sweep experiments share a run name"


def test_sources():
    train = data.stems("train")
    assert len(train) == 212 and len(data.stems("val")) == 60 and len(data.stems("test")) == 29
    lc = [data.resolve(f"main:train@{f}") for f in (0.25, 0.5, 0.75)]
    assert [len(x) for x in lc] == [53, 106, 159]
    assert lc[0] == lc[1][:53] and lc[1] == lc[2][:106], "learning-curve subsets must be nested"
    bush = data.resolve("sup:bush")
    assert len(bush) == 14 and not set(bush) & set(train)
    names = [s.removeprefix("sup_bush_") for s in bush[:2]]
    assert data.resolve(f"sup:bush:{names[1]},{names[0]}") == bush[:2], "a batch subset is the named images, sorted"
    with pytest.raises(ValueError):
        data.resolve("sup:bush:nope")
    with pytest.raises(ValueError):
        data.resolve(["main:train", "main:train"])


def test_supplemental_frames_load():
    s = data.resolve("sup:bush")[0]
    img, m = data.load_image(s), data.load_masks(s)
    assert m["train_car"].any() and m["train_car"].shape == img.shape[:2]
    assert not (m["graffiti"] & ~m["train_car"]).any(), "supplemental graffiti is clipped to the car"


def _real_experiments():
    for name, exps in {**experiments.all_experiments(), **experiments.sweep_experiments()}.items():
        for e in exps:
            if "syn" in e.train:
                continue  # resolving "syn" generates frames; covered by the synthetic run names below
            for seed in e.seeds:
                if run_done(e.run_name(seed)):
                    yield pytest.param(e, seed, id=e.run_name(seed))


@pytest.mark.parametrize("exp,seed", list(_real_experiments()))
def test_experiment_matches_saved_run(exp, seed):
    """Each experiment file reproduces the config and the exact training frames of its saved runs."""
    with data.use_labels(exp.labels):
        check_saved_config(exp.run_name(seed), exp.config_for(seed).to_dict(), data.resolve(exp.train))


def test_val_labels_fingerprint_has_a_snapshot():
    """Once the baseline is scored, it has a snapshot for the labels it trained on (later comparisons reuse it instead of rescoring):
    catches a change to the v1 val masks, which would silently force every table to be re-scored."""
    from graffiti.contact import current_snapshot
    if not list((paths.RUNS / BASELINE).glob("contact/*/summary.json")):
        pytest.skip(f"{BASELINE} not trained or not scored yet")
    with data.use_labels("v1"):
        fp = data.labels_fingerprint(data.stems("val"))
    assert current_snapshot(BASELINE, fp) is not None


@pytest.mark.slow
def test_rescoring_reproduces_the_baseline_snapshot(tmp_path):
    from graffiti.contact import contact_sheet, current_snapshot
    run = BASELINE
    if not run_done(run):
        pytest.skip(f"no weights for {run}")
    with data.use_labels("v1"):
        old = current_snapshot(run, data.labels_fingerprint(data.stems("val")))
    if old is None:
        pytest.skip(f"{run} has no scored snapshot yet")
    new = contact_sheet(run, sheet=False, out_root=tmp_path, labels="v1")
    for k in ("pooled_iou", "mean_iou_frames_with_graffiti", "coverage_mae_pp", "coverage_bias_pp", "max_abs_cov_err_pp"):
        assert old[k] == new[k], k
    a = list(csv.DictReader(open(old["dir"] / "per_frame.csv")))
    b = list(csv.DictReader(open(new["dir"] / "per_frame.csv")))
    assert [(r["stem"], r["cov_err"], r["tp"], r["fp"], r["fn"]) for r in a] == \
           [(r["stem"], r["cov_err"], r["tp"], r["fp"], r["fn"]) for r in b]
