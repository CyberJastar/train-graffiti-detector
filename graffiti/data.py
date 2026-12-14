"""Frames, masks, splits and data sources.

Every frame has a stem (its name without the extension) that also says where it lives:
    "001" … "301"         the main dataset: datasets/main/images, with masks in build/main/masks
    "sup_<batch>_<name>"  supplemental frames, used only to train Model 2: build/supplemental
    "syn_000" …           synthetic copy-paste frames, used only to train Model 2: build/synthetic
That way the loaders below work for any frame, with no setup per experiment.

A training set is a list of *sources* (see `resolve`):
    "main:train", "main:val", "main:test"   a split of the main dataset
    "main:train@0.25"                       the first 25% of a fixed shuffle of the train split (learning curve)
    "sup:bush"                              one supplemental batch
    "sup:add:0032,0429"                     only these images of a batch (named as in the batch's images/ folder)
    "syn"                                   the synthetic frames made from the train split (generated if needed)
    "run:car_r34_v1_s124:train"             exactly the frames a saved run used
"""
import csv
import functools
import hashlib
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import paths
from .config import CLASSES, PAD_MULTIPLE

SPLIT_NAMES = ("train", "val", "test")

# Images are normalized with the ImageNet mean and std (input range [0, 1]), which is what all the pretrained encoders
# used here expect. check_encoder_normalization() refuses an encoder that wants something else.
IMG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], np.float32)


def check_encoder_normalization(encoder):
    """Raise if the encoder's pretrained weights expect a different normalization than IMG_MEAN / IMG_STD, since the
    model would then silently get the wrong inputs."""
    import segmentation_models_pytorch as smp
    p = smp.encoders.get_preprocessing_params(encoder)
    if (list(p.get("input_range", [0, 1])) != [0, 1] or not np.allclose(p["mean"], IMG_MEAN)
            or not np.allclose(p["std"], IMG_STD)):
        raise ValueError(f"encoder {encoder!r} expects mean {p['mean']}, std {p['std']}, range {p.get('input_range')}; "
                         f"graffiti.data normalizes with ImageNet stats {IMG_MEAN.tolist()} / {IMG_STD.tolist()}")


# ---------------------------------------------------------------- splits
@lru_cache(maxsize=1)
def _splits():
    p = paths.MAIN / "splits.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: the main dataset isn't in datasets/main/")
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        r["coverage_pct"] = float(r["coverage_pct"])
    return rows


def reload():
    """Forget the cached splits, frame sizes and IDs, after `prepare` has rewritten them."""
    for f in (_splits, frame_size, _ls_ids, _supplemental_rows):
        f.cache_clear()


def splits():
    """The rows of datasets/main/splits.csv: stem, split, stratum and coverage_pct."""
    return _splits()


def stems(split):
    """The main-dataset frames in one split, in splits.csv order."""
    return [r["stem"] for r in _splits() if r["split"] == split]


def split_of(stem):
    return next((r["split"] for r in _splits() if r["stem"] == stem), None)


def splits_sha1():
    """A short hash of splits.csv. Every run records it, so it's clear which split a run was trained on."""
    return hashlib.sha1((paths.MAIN / "splits.csv").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- where a frame lives
def is_supplemental(stem):
    return str(stem).startswith("sup_")


def is_synthetic(stem):
    return str(stem).startswith("syn_")


def image_path(stem):
    if is_synthetic(stem):
        return paths.SYNTHETIC / "images" / f"{stem}.png"
    if is_supplemental(stem):
        return paths.SUPPLEMENTAL / "images" / f"{stem}.png"
    return paths.MAIN / "images" / f"{stem}.png"


_LABELS = None  # which label version the main dataset's masks come from; None means the current one (see use_labels)


def label_version(version):
    """The export file name for a label version: "v2" -> its file name, "current" or None -> None, and a file name
    is returned as is."""
    if version in (None, "current"):
        return None
    return paths.LABEL_VERSIONS.get(version, version)


def label_name(version):
    """The short name ("v2") for a label version, if it has one. None becomes "current"."""
    version = label_version(version)
    if version is None:
        return "current"
    return next((k for k, v in paths.LABEL_VERSIONS.items() if v == version), version)


@contextmanager
def use_labels(version):
    """Inside this block, the main dataset's masks come from label version `version`: "v1", "v2", "v3", a file name in
    datasets/main/exported-labels/, or None / "current" for the current labels. Supplemental and synthetic frames
    only have one version, so they're unaffected.
    This is how an experiment trains on its own labels, and how scoring with labels= works."""
    global _LABELS
    version = label_version(version)
    if version is not None and not (paths.LABEL_MASKS / version / "masks").exists():
        raise FileNotFoundError(f"label version {version!r} not built: run `python -m graffiti prepare` "
                                f"(needs {paths.EXPORTED_LABELS / (version + '.json')})")
    prev, _LABELS = _LABELS, version
    try:
        yield
    finally:
        _LABELS = prev


_KEEP = object()


def labels_option(fn):
    """Decorator that gives `fn` a `labels=` keyword, which runs it with that label version active.
    If labels= is left out, the version that's already active is kept, so nested calls inherit it."""
    @functools.wraps(fn)
    def wrapper(*args, labels=_KEEP, **kwargs):
        if labels is _KEEP:
            return fn(*args, **kwargs)
        with use_labels(labels):
            return fn(*args, **kwargs)
    return wrapper


def current_labels():
    """The active label version, or None for the current labels."""
    return _LABELS


def mask_path(stem, cls):
    if is_synthetic(stem):
        root = paths.SYNTHETIC
    elif is_supplemental(stem):
        root = paths.SUPPLEMENTAL
    else:
        root = paths.BUILD / "main" if _LABELS is None else paths.LABEL_MASKS / _LABELS
    return root / "masks" / f"{stem}__{cls}.png"


@lru_cache(maxsize=None)
def frame_size(stem):
    """A frame's (h, w), read from the PNG header without decoding the image."""
    with Image.open(image_path(stem)) as im:
        w, h = im.size
    return h, w


def load_image(stem):
    """A frame as an RGB image (H, W, 3)."""
    p = image_path(stem)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(stem, cls, shape=None):
    """One class's mask for a frame, as bool (H, W).
    Empty masks aren't saved, so a missing file means an empty mask (a car with no graffiti has no graffiti file).
    The exception is the car mask of supplemental and synthetic frames, which must exist.
    Passing `shape` saves reading the image size for missing masks, and is checked against masks that exist."""
    p = mask_path(stem, cls)
    if not p.exists():
        if cls == "train_car" and (is_supplemental(stem) or is_synthetic(stem)):
            raise FileNotFoundError(p)
        if not p.parent.exists():
            raise FileNotFoundError(f"{paths.MAIN_MASKS} missing: run `python -m graffiti prepare` first")
        return np.zeros(shape if shape is not None else frame_size(stem), bool)
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"could not read {p}")
    if shape is not None and m.shape != tuple(shape):
        raise ValueError(f"{p.name}: mask {m.shape} vs expected {tuple(shape)}")
    return m > 127


def load_masks(stem, classes=CLASSES, shape=None):
    """A frame's masks: {class: bool (H, W)}."""
    return {c: load_mask(stem, c, shape) for c in classes}


def preload(stems_, classes, workers=8):
    """Load many frames and their masks into memory: {stem: (image, {class: mask})}. Uses threads, which run in
    parallel here because OpenCV releases the GIL while decoding."""
    def one(s):
        img = load_image(s)
        return s, (img, load_masks(s, classes, shape=img.shape[:2]))
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, stems_))


def labels_fingerprint(stems_):
    """A short hash of these frames' graffiti and car masks. Scores record it, so it's always clear which labels they
    were computed against, and cached scores are redone when the labels change."""
    h = hashlib.sha1()
    for s in sorted(stems_):
        for c in ("graffiti", "train_car"):
            p = mask_path(s, c)
            h.update(p.read_bytes() if p.exists() else b"-")
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- regions and tensors
def care_region(car, margin=20):
    """Where graffiti predictions are trained and scored: the car mask grown by `margin` pixels (bool (H, W)).
    Graffiti on neighboring cars was never labeled, so outside this region a "miss" or a "false alarm" means nothing.
    margin=None gives the whole frame. Coverage itself still uses the exact car mask."""
    car = np.asarray(car, bool)
    if margin is None:
        return np.ones_like(car)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(car.astype(np.uint8), k).astype(bool)


def to_tensor_image(img):
    """An RGB image (H, W, 3) as the normalized tensor (3, H, W) the models take."""
    x = (img.astype(np.float32) / 255.0 - IMG_MEAN) / IMG_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def to_display_image(x):
    """Undo to_tensor_image, for plotting: a (3, H, W) tensor back to an RGB image (H, W, 3)."""
    x = x.detach().float().cpu().numpy().transpose(1, 2, 0) * IMG_STD + IMG_MEAN
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)


def pad_to_multiple(x, multiple=PAD_MULTIPLE, value=0, size=None):
    """Pad a tensor (…, H, W) on the bottom and right, up to a multiple of `multiple` (the U-Net needs this) or to an
    explicit `size` = (H', W'). Returns (padded tensor, original (h, w)) so the padding can be cropped off later."""
    h, w = x.shape[-2:]
    if size is None:
        size = (math.ceil(h / multiple) * multiple, math.ceil(w / multiple) * multiple)
    ph, pw = size[0] - h, size[1] - w
    if ph < 0 or pw < 0:
        raise ValueError(f"target size {size} smaller than input {(h, w)}")
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), value=value)
    return x, (h, w)


def collate_padded(batch):
    """Batch frames of different sizes by padding them all to the largest, rounded up to a multiple of 32.
    Items are (image (3, H, W), target (C, H, W), extras...); extras such as stems come back as lists.
    Returns (images, targets, valid, extras...), where `valid` (B, 1, H', W') marks the real pixels so the loss can
    ignore the padding."""
    hs, ws = zip(*(item[0].shape[-2:] for item in batch))
    size = (math.ceil(max(hs) / PAD_MULTIPLE) * PAD_MULTIPLE, math.ceil(max(ws) / PAD_MULTIPLE) * PAD_MULTIPLE)
    images, targets, valid = [], [], torch.zeros(len(batch), 1, *size, dtype=torch.bool)
    for i, (img, tgt, *_) in enumerate(batch):
        if tgt.shape[-2:] != img.shape[-2:]:
            raise ValueError(f"item {i}: target {tuple(tgt.shape)} vs image {tuple(img.shape)}")
        images.append(pad_to_multiple(img, size=size)[0])
        targets.append(pad_to_multiple(tgt, size=size)[0])
        valid[i, :, :img.shape[-2], :img.shape[-1]] = True
    extras = [list(col) for col in zip(*(item[2:] for item in batch))]
    return (torch.stack(images), torch.stack(targets), valid, *extras)


# ---------------------------------------------------------------- Label Studio IDs
@lru_cache(maxsize=1)
def _ls_ids():
    """Each frame's Label Studio task ID and inner ID, from mapping.csv and the export."""
    task = {Path(r["new_name"]).stem: int(r["task_id"]) for r in csv.DictReader(open(paths.MAIN / "mapping.csv"))}
    inner = {t["id"]: t.get("inner_id") for t in json.load(open(paths.MAIN / "export.json"))}
    return task, {s: inner.get(t) for s, t in task.items()}


def ls_task_id(stem):
    """The frame's Label Studio task ID (161–499). This is the ID the Label Studio UI shows, so use it to find a frame
    there."""
    return _ls_ids()[0].get(stem)


def ls_inner_id(stem):
    """Label Studio's per-project counter for the frame (2–340). The UI doesn't show it, but the export uses it."""
    return _ls_ids()[1].get(stem)


def stem_of_task(task_id):
    """The frame for a Label Studio task ID, or None."""
    return {t: s for s, t in _ls_ids()[0].items()}.get(int(task_id))


def frame_ids(stem):
    """All of a frame's IDs in one label for plots and tables, like 'frame 071 | LS task 238 | inner 79'."""
    return f"frame {stem} | LS task {ls_task_id(stem)} | inner {ls_inner_id(stem)}"


# ---------------------------------------------------------------- sources
@lru_cache(maxsize=1)
def _supplemental_rows():
    p = paths.SUPPLEMENTAL / "frames.csv"
    return tuple(csv.DictReader(open(p))) if p.exists() else ()


def supplemental_stems(batch):
    """The frames in one supplemental batch."""
    rows = [r for r in _supplemental_rows() if r["batch"] == batch]
    if not rows:
        raise FileNotFoundError(f"no supplemental batch {batch!r} in {paths.SUPPLEMENTAL}: run `python -m graffiti prepare`")
    return sorted(r["stem"] for r in rows)


def learning_curve_order():
    """The train split in one fixed random order, so learning-curve subsets are nested (25% ⊂ 50% ⊂ 75%)."""
    order = sorted(stems("train"))
    random.Random(0).shuffle(order)
    return order


def resolve(sources):
    """The frames for a list of sources (see the module docstring), in order. Raises if any frame appears twice."""
    if isinstance(sources, str):
        sources = [sources]
    out = []
    for src in sources:
        kind, _, arg = src.partition(":")
        if kind == "main":
            split, _, frac = arg.partition("@")
            if split not in SPLIT_NAMES:
                raise ValueError(f"{src!r}: split must be one of {SPLIT_NAMES}")
            if frac:
                if split != "train":
                    raise ValueError(f"{src!r}: subsets are only defined for the train split")
                order = learning_curve_order()
                out += order[:round(float(frac) * len(order))]
            else:
                out += stems(split)
        elif kind == "sup":
            batch, _, names = arg.partition(":")
            batch_stems = supplemental_stems(batch)
            if names:
                want = [f"sup_{batch}_{n}" for n in names.split(",")]
                missing = [w for w in want if w not in batch_stems]
                if missing:
                    raise ValueError(f"{src!r}: not in batch {batch!r}: {missing}")
                batch_stems = sorted(want)
            out += batch_stems
        elif kind == "syn":
            from .synthetic import generate_synthetic  # imported here because it's slow and rarely needed
            out += generate_synthetic(stems("train"))
        elif kind == "run":  # "run:<name>:train": exactly the frames a saved run used
            name, _, part = arg.rpartition(":")
            cfg = json.loads((paths.RUNS / name / "config.json").read_text())
            out += cfg["data"][part]["stems"]
        else:
            raise ValueError(f"unknown source {src!r}: use main:<split>[@fraction], sup:<batch>[:img,img...], syn or run:<name>:<part>")
    if len(out) != len(set(out)):
        raise ValueError(f"sources {sources} overlap: some frames would appear twice")
    return out
