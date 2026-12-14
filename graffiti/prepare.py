"""Build the training data in build/ from the raw data in datasets/. Run it after downloading the data and after any
change to the labels:

    python -m graffiti prepare

The main dataset (datasets/main):
  - Masks: the latest annotation of each Label Studio task in export.json becomes build/main/masks/<stem>__<class>.png
    (0/255, with no file for an empty class). Frames are matched to tasks by task ID through mapping.csv.
  - splits.csv: existing split assignments never change, so results stay comparable. Coverage and the coverage
    stratum are recomputed from the masks. Frames not in splits.csv yet get a stratified 70/20/10 split (seed 0).
The supplemental batches (paths.SUPPLEMENTAL_BATCHES) go into build/supplemental, for training Model 2 only.
  - Each frame needs a car mask. Graffiti and markings are clipped to it, since paint outside the visible car (strokes
    running into a bush, for example) isn't on the car.
Every saved label version (datasets/main/exported-labels/<version>.json) is built into build/labels/<version>/masks.
Synthetic frames aren't made here, but the first time an experiment uses them (source "syn").

Files that haven't changed aren't rewritten, so rerunning is cheap and the label fingerprints stay the same.
"""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from . import data, paths
from .config import CLASSES
from .labelstudio import annotation_masks, find_image, image_basename, latest_annotation

SPLIT_RATIOS = (0.7, 0.2, 0.1)  # train / val / test
COVERAGE_BINS = 3  # cars with graffiti are split into this many coverage strata, plus one for cars with none


def _write_mask(path, m):
    """Save a 0/1 mask as a 0/255 PNG, unless an identical one is already there. Returns True if it wrote the file."""
    if path.exists():
        old = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if old is not None and old.shape == m.shape and np.array_equal(old > 127, m > 0):
            return False
    cv2.imwrite(str(path), m.astype(np.uint8) * 255)
    return True


def _write_text_if_changed(path, text):
    """Write the file only if its contents would change. Returns True if it wrote it."""
    raw = text.encode()
    if path.exists() and path.read_bytes() == raw:
        return False
    path.write_bytes(raw)
    return True


# ---------------------------------------------------------------- main dataset
def build_main_masks(export=None, out=None, label="main"):
    """Build the main dataset's masks from a Label Studio export (by default datasets/main/export.json into
    build/main/masks). Stops with a list of problems if any task can't be turned into masks."""
    export = paths.MAIN / "export.json" if export is None else export
    out = paths.MAIN_MASKS if out is None else out
    tasks = json.loads(export.read_text())
    stem_of = {int(r["task_id"]): Path(r["new_name"]).stem for r in csv.DictReader(open(paths.MAIN / "mapping.csv"))}
    out.mkdir(parents=True, exist_ok=True)
    written, problems, seen = 0, [], set()
    for t in tasks:
        stem = stem_of.get(t["id"])
        if stem is None:
            problems.append(f"task {t['id']}: not in mapping.csv")
            continue
        img = data.image_path(stem)
        if not img.exists():
            problems.append(f"task {t['id']}: image {img.name} missing")
            continue
        ann = latest_annotation(t)
        if ann is None:
            problems.append(f"task {t['id']} ({stem}): no annotation")
            continue
        h, w = data.frame_size(stem)
        masks = annotation_masks(ann, size=(w, h), where=f"task {t['id']} ({stem})")
        if not masks.get("train_car", np.zeros(1)).any():
            problems.append(f"task {t['id']} ({stem}): no train_car mask")
            continue
        for c in CLASSES:
            p = out / f"{stem}__{c}.png"
            if c in masks and masks[c].any():
                written += _write_mask(p, masks[c])
                seen.add(p.name)
            elif p.exists():  # the class was removed in a relabel, so drop its old mask
                p.unlink(); written += 1
    stale = [p for p in out.glob("*.png") if p.name not in seen]
    for p in stale:
        p.unlink()
    if problems:
        sys.exit("prepare: fix these in the Label Studio export first:\n  " + "\n  ".join(problems))
    print(f"{label}: {len(tasks)} tasks -> {len(seen)} masks in {out} ({written} written, {len(stale)} stale removed)")


def _coverage(stem):
    """A frame's labeled coverage, in percent."""
    car = data.load_mask(stem, "train_car")
    if not car.any():
        sys.exit(f"{stem}: missing or empty train_car mask; coverage is undefined.")
    g = data.load_mask(stem, "graffiti", shape=car.shape)
    return 100.0 * (g & car).sum() / car.sum()


def _stratify(cov, n_bins=COVERAGE_BINS):
    """Give each frame a stratum: 0 for no graffiti, then 1..n_bins by coverage quantile. Splitting within strata keeps
    the mix of clean, light and heavy cars the same in train, val and test."""
    tagged = sorted(v for v in cov.values() if v > 0)
    edges = np.quantile(tagged, np.linspace(0, 1, n_bins + 1)[1:-1]) if tagged else []
    return {s: 0 if v == 0 else 1 + int(np.searchsorted(edges, v, side="right")) for s, v in cov.items()}


def _assign(stems_, strata, ratios, rng):
    """Split frames into train / val / test by `ratios`, separately within each stratum."""
    out = {}
    for k in sorted(set(strata[s] for s in stems_)):
        group = sorted(s for s in stems_ if strata[s] == k)
        rng.shuffle(group)
        n_test, n_val = round(len(group) * ratios[2]), round(len(group) * ratios[1])
        for i, s in enumerate(group):
            out[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def update_splits():
    """Recompute coverage and strata in datasets/main/splits.csv. Existing split assignments are always kept; only new
    frames get assigned."""
    stems_ = sorted(p.stem for p in (paths.MAIN / "images").glob("*.png"))
    csv_path = paths.MAIN / "splits.csv"
    prev = {r["stem"]: r["split"] for r in csv.DictReader(open(csv_path))} if csv_path.exists() else {}
    data.reload()
    cov = {s: _coverage(s) for s in stems_}
    strata = _stratify(cov)
    new = [s for s in stems_ if s not in prev]
    split = {**{s: v for s, v in prev.items() if s in cov}, **_assign(new, strata, SPLIT_RATIOS, random.Random(0))}
    if new:
        print(f"splits: {len(new)} new frame(s) assigned: {sorted(new)}")
    lines = ["stem,split,stratum,coverage_pct"] + [f"{s},{split[s]},{strata[s]},{cov[s]:.3f}" for s in stems_]
    # \r\n line endings, matching what csv.writer wrote originally, so an unchanged file stays byte-identical
    changed = _write_text_if_changed(csv_path, "\r\n".join(lines) + "\r\n")
    data.reload()
    counts = {sp: sum(v == sp for v in split.values()) for sp in data.SPLIT_NAMES}
    print(f"splits: {counts} | coverage {'updated' if changed else 'unchanged'} in {csv_path}")


# ---------------------------------------------------------------- supplemental batches
def import_supplemental(batch, folder):
    """Import a supplemental batch from datasets/<folder>/ (images/ and export.json) into build/supplemental, named
    sup_<batch>_<image name>. Replaces whatever was there for that batch."""
    src = paths.DATASETS / folder
    tasks = json.loads((src / "export.json").read_text())
    index = {p.name: p for p in (src / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}}
    frames, problems = [], []
    for t in sorted(tasks, key=lambda t: t["id"]):
        where = f"{folder} task {t['id']}"
        ann = latest_annotation(t)
        img_path = find_image(image_basename(t), index)
        if ann is None or img_path is None:
            problems.append(f"{where}: " + ("no annotation" if ann is None else f"image {image_basename(t)} not found"))
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        try:
            masks = annotation_masks(ann, size=(w, h), where=where)
        except ValueError as e:
            problems.append(str(e)); continue
        car = masks.get("train_car")
        if car is None or not car.any():
            problems.append(f"{where}: no train_car mask"); continue
        clipped = {}
        for c in ("graffiti", "marking"):
            if c in masks:
                clipped[c] = int((masks[c] & (1 - car)).sum())
                masks[c] = masks[c] & car
                if not masks[c].any():
                    del masks[c]
        g = masks.get("graffiti")
        frames.append(dict(stem=f"sup_{batch}_{img_path.stem}", img_path=img_path, img=img, masks=masks,
                           row=dict(batch=batch, ls_task_id=t["id"], ls_inner_id=t.get("inner_id", ""), source_image=img_path.name,
                                    width=w, height=h, car_px=int(car.sum()),
                                    coverage_pct=f"{0 if g is None else 100 * g.sum() / car.sum():.3f}",
                                    graffiti_clipped_px=clipped.get("graffiti", 0), marking_clipped_px=clipped.get("marking", 0))))
    if problems:
        sys.exit("prepare: supplemental batch problems:\n  " + "\n  ".join(problems))

    out = paths.SUPPLEMENTAL
    for sub in ("images", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    keep = set()
    for f in frames:
        dst = out / "images" / f"{f['stem']}.png"
        keep.add(dst)
        if not dst.exists():
            if f["img_path"].suffix.lower() == ".png":
                shutil.copy2(f["img_path"], dst)
            else:
                cv2.imwrite(str(dst), f["img"])
        for c, m in f["masks"].items():
            p = out / "masks" / f"{f['stem']}__{c}.png"
            _write_mask(p, m); keep.add(p)
    for p in list((out / "images").glob(f"sup_{batch}_*")) + list((out / "masks").glob(f"sup_{batch}_*")):
        if p not in keep:
            p.unlink()
    csv_path = out / "frames.csv"
    rows = [r for r in csv.DictReader(open(csv_path)) if r["batch"] != batch] if csv_path.exists() else []
    rows += [{"stem": f["stem"], **f["row"]} for f in frames]
    rows.sort(key=lambda r: r["stem"])
    fields = ["stem", "batch", "ls_task_id", "ls_inner_id", "source_image", "width", "height", "car_px", "coverage_pct",
              "graffiti_clipped_px", "marking_clipped_px"]
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader(); wr.writerows(rows)
    cov = np.array([float(f["row"]["coverage_pct"]) for f in frames])
    print(f"supplemental '{batch}' ({folder}): {len(frames)} frames, mean coverage {cov.mean():.2f}%")


def prepare():
    """Build everything in build/ from datasets/: masks, splits, every label version and the supplemental batches."""
    if not (paths.MAIN / "export.json").exists():
        sys.exit(f"{paths.MAIN}/export.json missing: download the dataset first (`python -m graffiti fetch-data`)")
    build_main_masks()
    update_splits()
    for exp in sorted(paths.EXPORTED_LABELS.glob("*.json")) if paths.EXPORTED_LABELS.exists() else []:
        build_main_masks(exp, paths.LABEL_MASKS / exp.stem / "masks", label=f"labels {exp.stem}")
    for batch, folder in paths.SUPPLEMENTAL_BATCHES.items():
        if (paths.DATASETS / folder / "export.json").exists():
            import_supplemental(batch, folder)
        else:
            print(f"supplemental '{batch}': datasets/{folder}/ not found, skipped")
    data.reload()
