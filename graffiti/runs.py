"""Saved runs: runs/<name>/{config.json, metrics.json, history.csv, model.pt, val_per_frame.csv, contact/...}."""
import csv
import json
import math
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch

from . import paths
from .config import DEVICE, RUNTIME_KEYS
from .data import splits_sha1


def _jsonable(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (Path, torch.device, torch.dtype)): return str(o)
    if isinstance(o, (set, tuple)): return list(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=_jsonable, allow_nan=False) + "\n")


def _clean_nan(o):
    """NaN -> None recursively (JSON has no NaN)."""
    if isinstance(o, float) and math.isnan(o): return None
    if isinstance(o, dict): return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean_nan(v) for v in o]
    return o


def run_dir(name):
    return paths.RUNS / name


def run_done(name):
    return (run_dir(name) / "model.pt").exists()


def save_run(name, config, metrics, model=None, history=None, data=None, extra=None, overwrite=False):
    """Write a run to runs/<name>/ and return the folder.

    config   : hyperparameters (dict)
    metrics  : final metrics (dict), e.g. {"val_iou": ..., "best_epoch": ...}
    model    : nn.Module; its state_dict goes to model.pt
    history  : list of per-epoch dicts -> history.csv
    data     : {"train": [stems], "val": [stems], ...} -> stem lists + counts in config.json
    extra    : more top-level config.json fields (e.g. the train sources)
    If runs/<name>/ already exists and overwrite=False, a timestamp is appended to the name instead."""
    out = run_dir(name)
    if out.exists() and not overwrite:
        out = paths.RUNS / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
        print(f"runs/{name} exists; saving to {out}")
    out.mkdir(parents=True, exist_ok=True)

    meta = {
        "name": out.name,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "splits_sha1": splits_sha1(),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "smp": smp.__version__,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else DEVICE},
        **(extra or {}),
    }
    if data:
        meta["data"] = {k: {"n": len(v), "stems": sorted(v)} for k, v in data.items() if v is not None}
    write_json(out / "config.json", _clean_nan({**meta, "config": config}))
    write_json(out / "metrics.json", _clean_nan(metrics))

    if history:
        keys = list(dict.fromkeys(k for row in history for k in row))  # union, first-seen order
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(history)
    if model is not None:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    return out


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def load_run(name, model=None):
    """A saved run as dict(config, metrics, history). If `model` is given, its weights are loaded from model.pt."""
    d = run_dir(name)
    run = {"config": json.loads((d / "config.json").read_text()),
           "metrics": json.loads((d / "metrics.json").read_text()), "history": []}
    if (d / "history.csv").exists():
        with open(d / "history.csv") as f:
            run["history"] = [{k: float(v) if v not in ("", None) else np.nan for k, v in r.items()}
                              for r in csv.DictReader(f)]
    if model is not None:
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        run["model"] = model
    return run


def list_runs():
    """One row per run (name, saved_at, n_train, splits hash, + flattened metrics), oldest first."""
    rows = []
    for d in sorted(p for p in paths.RUNS.iterdir() if (p / "metrics.json").exists()):
        cfg = json.loads((d / "config.json").read_text())
        row = {"run": d.name, "saved_at": cfg.get("saved_at"), "splits": cfg.get("splits_sha1"),
               "n_train": cfg.get("data", {}).get("train", {}).get("n")}
        row.update(json.loads((d / "metrics.json").read_text()))
        rows.append(row)
    return sorted(rows, key=lambda r: r["saved_at"] or "")


def latest_run(prefix):
    """Name of the most recently saved run in runs/ whose name starts with prefix (by saved_at in config.json)."""
    runs = [d for d in paths.RUNS.glob(f"{prefix}*") if (d / "model.pt").exists() and (d / "config.json").exists()]
    assert runs, f"no saved runs matching runs/{prefix}*"
    return max(runs, key=lambda d: json.loads((d / "config.json").read_text())["saved_at"]).name


def check_saved_config(name, config, train_stems=None, train_labels_fingerprint=None):
    """Check that a saved run was trained with this config (a dict) and these training frames, so a run is never
    silently reused for a different experiment. Raises ValueError on a real difference. Returns notes for minor ones,
    such as settings that were added after the run was saved."""
    saved = json.loads((run_dir(name) / "config.json").read_text())
    want = json.loads(json.dumps(config, default=_jsonable))  # round-trip through JSON so tuples become lists, as saved
    have = saved["config"]
    diffs, notes = [], []
    for k in sorted(set(want) | set(have)):
        if k in RUNTIME_KEYS:
            continue
        if k not in have:
            notes.append(f"{name}: saved before '{k}' existed (requested {want[k]!r})")
        elif k not in want:
            notes.append(f"{name}: saved run has '{k}' = {have[k]!r}, not in this config")
        elif have[k] != want[k]:
            diffs.append(f"{k}: saved {have[k]!r} vs requested {want[k]!r}")
    if train_stems is not None and "data" in saved:
        got = saved["data"]["train"]["stems"]
        if sorted(got) != sorted(train_stems):
            a, b = set(got), set(train_stems)
            diffs.append(f"train frames differ: {len(b - a)} requested but not used, {len(a - b)} used but not requested")
    fp = saved.get("train_labels_fingerprint")
    if train_labels_fingerprint is not None and fp is not None and fp != train_labels_fingerprint:
        notes.append(f"{name}: trained on train labels {fp} ({saved.get('labels')}), they are now {train_labels_fingerprint}: "
                     "the labels changed since; retrain under a new name to use the new ones")
    if diffs:
        raise ValueError(f"runs/{name} exists but was trained differently:\n  " + "\n  ".join(diffs)
                         + "\nGive the experiment a new name (or delete the run) instead of reusing it.")
    return notes
