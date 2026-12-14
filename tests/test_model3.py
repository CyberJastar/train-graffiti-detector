"""Model 3 (GraffitiConfig.marking_head): a second output for markings. Graffiti stays output 0, and the marking output
gets no loss on frames whose markings aren't labeled."""
import numpy as np
import torch

from graffiti import data
from graffiti.config import GraffitiConfig
from graffiti.seg import (GraffitiCropDataset, build_graffiti_model, graffiti_channels, graffiti_loss,
                          has_marking_labels)


def _frame_with_marking():
    return next(s for s in data.stems("train") if data.load_mask(s, "marking").any())


def test_model2_unchanged():
    s = data.stems("train")[0]
    ds = GraffitiCropDataset([s], GraffitiConfig(), seed=0)
    _, tgt, valid, _ = ds[0]
    assert tgt.shape[0] == valid.shape[0] == 1
    assert graffiti_channels(GraffitiConfig()) == ["graffiti"]


def test_model3_crops_and_loss():
    cfg = GraffitiConfig(marking_head=True)
    s, sup = _frame_with_marking(), data.resolve("sup:bush")[0]
    assert has_marking_labels(s) and not has_marking_labels(sup)
    ds = GraffitiCropDataset([s, sup], cfg, seed=0)
    rng = np.random.default_rng(0)
    im, tgt, valid, _ = ds.crop(s, rng)
    assert tgt.shape == valid.shape == (2, *im.shape[:2])
    assert (valid[1] == valid[0]).all(), "labeled frame: the marking output is scored where graffiti is"
    _, tgt_s, valid_s, _ = ds.crop(sup, rng)
    assert valid_s[0].any() and not valid_s[1].any(), "no marking labels: no marking loss"
    x, t, v, _ = ds[0]
    assert t.shape == v.shape == (2, *x.shape[1:]) and v.dtype == torch.bool
    model = build_graffiti_model(cfg, pretrained=False).eval()
    with torch.no_grad():
        logits = model(x[None, :, :256, :256])
    assert logits.shape[1] == 2
    loss = graffiti_loss(logits, t[None, :, :256, :256], v[None, :, :256, :256])
    assert torch.isfinite(loss)


def test_model3_evaluate_scores_graffiti_only():
    from graffiti.car import CarDataset, whole_frame_loader
    from graffiti.config import DEVICE
    from graffiti.seg import evaluate_graffiti, load_val_aux
    stems_ = data.stems("val")[:2]
    dl = whole_frame_loader(CarDataset(stems_, target_cls="graffiti"), 1, False, 0)
    aux = load_val_aux(dl.dataset.stems)
    torch.manual_seed(0)
    m3 = build_graffiti_model(GraffitiConfig(marking_head=True), pretrained=False).to(DEVICE).eval()
    s3, rows = evaluate_graffiti(m3, dl, aux)
    assert "val_marking_iou_pooled" in s3 and len(rows) == 2
    # output 0 alone, as a 1-output model with the same weights, must give the same graffiti scores
    m2 = build_graffiti_model(GraffitiConfig(), pretrained=False).to(DEVICE).eval()
    sd = {k: (v[:1] if k.startswith("segmentation_head") else v) for k, v in m3.state_dict().items()}
    m2.load_state_dict(sd)
    s2, _ = evaluate_graffiti(m2, dl, aux)
    assert "val_marking_iou_pooled" not in s2
    for k in ("val_iou_pooled", "val_cov_mae", "val_loss"):
        assert abs(s2[k] - s3[k]) < 1e-3, k
