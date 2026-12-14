"""Mask metrics, the training loss and the statistics used to compare runs. Metrics take bool masks of the same
shape."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import SEED


def _counts(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} vs gt {gt.shape}")
    tp = int(np.count_nonzero(pred & gt))
    return tp, int(np.count_nonzero(pred)) - tp, int(np.count_nonzero(gt)) - tp  # tp, fp, fn


def iou(pred, gt, empty=np.nan):
    """|P ∩ G| / |P ∪ G|. When both masks are empty it returns `empty` (NaN by default), so averaging with np.nanmean
    skips cars with no graffiti instead of counting them as perfect."""
    tp, fp, fn = _counts(pred, gt)
    return tp / (tp + fp + fn) if tp + fp + fn else empty


def dice(pred, gt, empty=np.nan):
    tp, fp, fn = _counts(pred, gt)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else empty


def pooled_iou(pairs):
    """IoU over a whole dataset: the pixel counts are summed over every (pred, gt) pair before dividing. Bigger frames
    weigh more, and frames with no graffiti need no special handling."""
    tp = fp = fn = 0
    for p, g in pairs:
        a, b, c = _counts(p, g); tp += a; fp += b; fn += c
    return tp / (tp + fp + fn) if tp + fp + fn else np.nan


def boundary(m):
    """The mask's edge: pixels with a neighbor outside the mask."""
    m = np.asarray(m, np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def boundary_f1(pred, gt, tol_px=3, empty=np.nan):
    """How well the edges line up. A predicted edge pixel counts as correct if a labeled edge pixel is within tol_px,
    and the other way round; this is the F1 of the two."""
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return empty
    if not bp.any() or not bg.any():
        return 0.0
    d_to_gt = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 3)
    d_to_pred = cv2.distanceTransform((~bp).astype(np.uint8), cv2.DIST_L2, 3)
    precision = (d_to_gt[bp] <= tol_px).mean()
    recall = (d_to_pred[bg] <= tol_px).mean()
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def area_error_pct(pred, gt):
    """Signed area error in percent, 100 * (|P| - |G|) / |G|. Positive means the prediction is too big; for the car,
    that pushes the coverage too low."""
    g = np.count_nonzero(gt)
    return 100.0 * (np.count_nonzero(pred) - g) / g if g else np.nan


def coverage_pct(graffiti, car):
    """The quantity the project measures: |G ∩ C| / |C| in percent."""
    return 100.0 * (graffiti & car).sum() / max(car.sum(), 1)


def bootstrap_ci(values, n=10_000, alpha=0.05, seed=SEED):
    """The mean and its (1 - alpha) confidence interval, by resampling cars with replacement. NaNs are dropped.
    Returns (mean, lo, hi)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def masked_dice_bce(logits, target, valid=None, bce_weight=0.5, smooth=1.0, return_parts=False):
    """The training loss: bce_weight * BCE + (1 - bce_weight) * soft Dice, counting only valid pixels.

    logits, target: (B, C, H, W). valid: (B, 1, H, W) bool, or None if every pixel counts. Padding and pixels far
    off the car are marked invalid so they don't affect training.
    BCE is the mean over valid pixels. Dice is summed over the whole batch per channel, which keeps it stable when some
    crops have no graffiti, then averaged over channels. Always computed in float32, even under bf16 autocast."""
    logits, target = logits.float(), target.float()
    w = torch.ones_like(target[:, :1]) if valid is None else valid.to(logits.dtype)
    w = w.expand_as(target)
    n = w.sum().clamp_min(1.0)

    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / n

    prob = torch.sigmoid(logits) * w
    tgt = target * w
    dims = (0, 2, 3)  # per channel, summed over batch and pixels
    inter = (prob * tgt).sum(dims)
    denom = prob.sum(dims) + tgt.sum(dims)
    dice_loss = 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()

    loss = bce_weight * bce + (1.0 - bce_weight) * dice_loss
    if return_parts:
        return loss, {"bce": bce.item(), "dice": dice_loss.item()}
    return loss


def welch_t(a, b):
    """Welch's t for mean(b) - mean(a), for comparing two sets of seeds. With 3 seeds each, |t| ≳ 3 is a clear
    difference and 1.5–3 is suggestive."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (b.mean() - a.mean()) / se if se else np.nan
