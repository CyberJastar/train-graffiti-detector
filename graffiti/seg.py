"""Model 2: graffiti segmentation.

It trains on random full-resolution crops instead of whole frames. Graffiti is small relative to the frame, and
crops biased toward graffiti let the model see far more of it per step. It still predicts whole frames in one pass.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch

from .car import CarDataset, freeze_encoder_bn, lr_lambda, whole_frame_loader
from .config import AMP_DTYPE, DEVICE, GRAFFITI_CHANNELS, MODEL3_CHANNELS, SEED, GraffitiConfig, seed_everything
from .data import (care_region, check_encoder_normalization, frame_size, is_supplemental, is_synthetic, load_masks,
                   pad_to_multiple, preload, to_tensor_image)
from .metrics import _counts, boundary_f1, masked_dice_bce
from .runs import load_run, save_run, write_rows

graf_aug = A.Compose([
    A.HorizontalFlip(p=0.5),  # no vertical flips, since rail cars are never upside down
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02, p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.1),
])

# Stronger colour and contrast changes, aimed at the model's blind spots: faint tags and low-contrast autoracks.
# There's no rescaling, because everything runs at the frames' native resolution.
graf_aug_strong = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03, p=0.8),
    A.RandomGamma(gamma_limit=(70, 150), p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=(-0.4, 0.0), p=0.3),  # contrast reduction only
    A.CLAHE(clip_limit=2.0, p=0.1),
    A.OneOf([A.GaussNoise(std_range=(0.02, 0.06)), A.ImageCompression(quality_range=(50, 90))], p=0.2),
    A.GaussianBlur(blur_limit=(3, 5), p=0.1),
])

GRAF_AUGS = {"base": graf_aug, "strong": graf_aug_strong}  # picked by GraffitiConfig.aug

CENTER_KINDS = ("graffiti", "train_car", "uniform")  # what a training crop is centered on


class GraffitiCropDataset(torch.utils.data.Dataset):
    """Random full-resolution training crops for Model 2. Each frame gives crops_per_frame crops per epoch.

    Where a crop is centered, with the probabilities in cfg["center_p"]: on a random graffiti pixel, a random car
    pixel, or anywhere in the frame. Frames with no graffiti split that chance between the other two. The chosen pixel
    lands somewhere in the central half of the crop rather than always dead center, and the crop stays inside the frame.

    Each item is (normalized image (3, h, w), 0/1 target (C, h, w), valid (C, h, w), stem). The target is graffiti,
    plus markings for Model 3.
    `valid` marks the pixels the loss counts: the car plus cfg["off_car_margin"], since graffiti on neighboring cars
    isn't labeled. Inside that region, graffiti isn't clipped to the car mask, so pieces running over the edge count.
    For Model 2 (C = 1), markings are just background. For Model 3 (cfg marking_head, C = 2), channel 1 is the marking
    mask, which only counts on frames whose markings were labeled (see has_marking_labels)."""

    MAX_COORDS = 20_000  # crop centers are drawn from at most this many pixels per class and frame, to save memory

    def __init__(self, stems, cfg=None, aug=None, seed=SEED):
        cfg = GraffitiConfig.coerce(cfg).to_dict()
        self.stems, self.aug = list(stems), aug
        self.crop_hw, self.n_per = tuple(cfg["crop"]), cfg["crops_per_frame"]
        self.p = np.asarray(cfg["center_p"], float)
        self.marking = bool(cfg.get("marking_head"))
        self.data = preload(sorted(set(self.stems)), ["graffiti", "train_car"] + (["marking"] if self.marking else []))
        margin = cfg.get("off_car_margin")
        self.care = {s: care_region(m["train_car"], margin) for s, (_, m) in self.data.items()}
        rng = np.random.default_rng(seed)
        self.coords = {s: {c: self._coords(m[c], rng) for c in ("graffiti", "train_car")} for s, (_, m) in self.data.items()}

    @classmethod
    def _coords(cls, mask, rng):
        """The (y, x) of the mask's pixels, randomly thinned to MAX_COORDS."""
        ys, xs = np.nonzero(mask)
        if len(ys) > cls.MAX_COORDS:
            keep = rng.choice(len(ys), cls.MAX_COORDS, replace=False)
            ys, xs = ys[keep], xs[keep]
        return np.stack([ys, xs], 1).astype(np.int32)

    def __len__(self):
        return len(self.stems) * self.n_per

    def crop_box(self, s, rng):
        """Pick one random crop of frame s. Returns (y0, x0, height, width, what it's centered on)."""
        img, _ = self.data[s]
        h, w = img.shape[:2]
        ch, cw = min(self.crop_hw[0], h), min(self.crop_hw[1], w)
        kinds = [k for k in range(3) if k == 2 or len(self.coords[s][CENTER_KINDS[k]])]
        p = self.p[kinds] / self.p[kinds].sum()
        kind = kinds[rng.choice(len(kinds), p=p)]
        if kind == 2:
            cy, cx = int(rng.integers(h)), int(rng.integers(w))
        else:
            pts = self.coords[s][CENTER_KINDS[kind]]
            cy, cx = pts[rng.integers(len(pts))]
            cy += int(rng.integers(-ch // 4, ch // 4 + 1)); cx += int(rng.integers(-cw // 4, cw // 4 + 1))
        y0 = int(np.clip(cy - ch // 2, 0, h - ch)); x0 = int(np.clip(cx - cw // 2, 0, w - cw))
        return y0, x0, ch, cw, CENTER_KINDS[kind]

    def crop(self, s, rng, aug=None):
        """One random crop as numpy arrays: (image (h, w, 3), target, valid, box). target and valid are (h, w) for
        Model 2, and (2, h, w) = [graffiti, marking] for Model 3."""
        img, m = self.data[s]
        y0, x0, ch, cw, kind = box = self.crop_box(s, rng)
        win = (slice(y0, y0 + ch), slice(x0, x0 + cw))
        im = img[win]
        vd = self.care[s][win].astype(np.uint8)
        tgts, vals = [m["graffiti"][win].astype(np.uint8)], [vd]
        if self.marking:
            tgts.append(m["marking"][win].astype(np.uint8))
            vals.append(vd if has_marking_labels(s) else np.zeros_like(vd))
        if aug is not None:
            out = aug(image=im, masks=tgts + vals)
            im, k = out["image"], len(tgts)
            tgts, vals = list(out["masks"][:k]), list(out["masks"][k:])
        ph, pw = self.crop_hw[0] - im.shape[0], self.crop_hw[1] - im.shape[1]
        # A frame smaller than the crop (say, 768 px crops on a 592 px frame) is padded up to the crop size, so every
        # item in a batch has the same shape. The padding isn't valid, so the loss ignores it.
        if ph > 0 or pw > 0:
            pad = ((0, max(ph, 0)), (0, max(pw, 0)))
            im = np.pad(im, pad + ((0, 0),), mode="reflect")
            tgts, vals = [np.pad(t, pad) for t in tgts], [np.pad(v, pad) for v in vals]
        if self.marking:
            return im, np.stack(tgts), np.stack(vals), box
        return im, tgts[0], vals[0], box

    def __getitem__(self, i):
        s = self.stems[i // self.n_per]
        # Draw the seed from torch, which seeds each DataLoader worker differently, so workers don't repeat crops
        rng = np.random.default_rng(int(torch.randint(0, 2**62, ()).item()))
        im, mk, vd, _ = self.crop(s, rng, self.aug)
        mk, vd = torch.from_numpy(np.ascontiguousarray(mk)), torch.from_numpy(np.ascontiguousarray(vd))
        if mk.ndim == 2:
            mk, vd = mk[None], vd[None]
        return to_tensor_image(im), mk.float(), vd.bool(), s


def has_marking_labels(stem):
    """Whether a frame's markings were labeled. Every main-dataset frame has them (an empty mask means it has none);
    the supplemental and synthetic frames don't."""
    return not (is_supplemental(stem) or is_synthetic(stem))


def graffiti_channels(cfg):
    """The names of the model's outputs: ["graffiti"] for Model 2, ["graffiti", "marking"] for Model 3."""
    return MODEL3_CHANNELS if GraffitiConfig.coerce(cfg).marking_head else GRAFFITI_CHANNELS


def build_graffiti_model(cfg=None, pretrained=True):
    """A U-Net with one output per channel, with ImageNet weights in the encoder unless pretrained=False."""
    cfg = GraffitiConfig.coerce(cfg)
    check_encoder_normalization(cfg.encoder)
    return smp.Unet(cfg.encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3,
                    classes=len(graffiti_channels(cfg)))


def graffiti_loss(logits, target, valid=None, cfg=None, return_parts=False):
    """The graffiti loss. "dice_bce" sums Dice over the whole batch, so crops with no graffiti don't destabilize it."""
    loss = (cfg or {}).get("loss", "dice_bce")
    if loss == "dice_bce":
        return masked_dice_bce(logits, target, valid, return_parts=return_parts)
    raise NotImplementedError(f"loss {loss!r}")


def load_val_aux(stems_, margin=20):
    """The other masks that scoring Model 2 on val needs, besides graffiti: {stem: {"train_car", "marking", "care"}}.
    "care" is the car plus `margin` pixels, the only region that's scored (graffiti on other cars isn't labeled).
    Loaded once, in parallel, because it's reused every epoch."""
    def one(s):
        m = load_masks(s, ["train_car", "marking"], shape=frame_size(s))
        m["care"] = care_region(m["train_car"], margin)
        return s, m
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, stems_))


@torch.no_grad()
def evaluate_graffiti(model, loader, aux, threshold=0.5, boundary=False):
    """Score Model 2 on whole val frames, with the padding cropped off. aux comes from load_val_aux(val stems).
    Returns (summary, per-frame rows).

    Only the pixels in aux[s]["care"] (the car plus a margin) are scored or count toward the val loss.
    Per frame: pixel counts, IoU and Dice (NaN when there's no graffiti), labeled and predicted coverage using the
    labeled car mask, how many marking pixels are called graffiti, and boundary F1 if asked.
    The summary has val_iou_pooled (used to pick the best epoch), pooled Dice, mean IoU over frames with graffiti,
    coverage MAE and bias (pp), the coverage predicted on cars with no graffiti, and the share of marking pixels called
    graffiti. For Model 3, all of that uses the graffiti output; the marking output adds val_marking_iou_pooled."""
    model.eval()
    rows, loss_sum, n_batches = [], 0.0, 0
    for imgs, tgts, valid, stems_ in loader:
        imgs, tgts, valid = imgs.to(DEVICE, non_blocking=True), tgts.to(DEVICE), valid.to(DEVICE)
        care = torch.zeros_like(valid)
        for i, s in enumerate(stems_):
            h, w = frame_size(s)
            care[i, 0, :h, :w] = torch.from_numpy(aux[s]["care"])
        valid = valid & care
        with torch.autocast(DEVICE, dtype=AMP_DTYPE):
            logits = model(imgs)
        mark_pred = torch.sigmoid(logits[:, 1:2].float()) > threshold if logits.shape[1] > 1 else None
        logits = logits[:, :1]  # graffiti is the only output that's scored and used to pick the best epoch
        loss_sum += graffiti_loss(logits, tgts, valid).item(); n_batches += 1
        pred = (torch.sigmoid(logits.float()) > threshold) & valid
        gt = (tgts > 0.5) & valid
        for i, s in enumerate(stems_):
            h, w = frame_size(s)
            p, g = pred[i, 0, :h, :w], gt[i, 0, :h, :w]
            car = torch.from_numpy(aux[s]["train_car"]).to(DEVICE)
            mark = torch.from_numpy(aux[s]["marking"]).to(DEVICE) & ~g
            tp = (p & g).sum().item(); fp = (p & ~g).sum().item(); fn = (~p & g).sum().item()
            n_car = max(car.sum().item(), 1)
            gt_cov, pred_cov = 100.0 * (g & car).sum().item() / n_car, 100.0 * (p & car).sum().item() / n_car
            row = {"stem": s, "iou": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
                   "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
                   "gt_cov": gt_cov, "pred_cov": pred_cov, "cov_err": pred_cov - gt_cov,
                   "tp": tp, "fp": fp, "fn": fn, "marking_px": mark.sum().item(), "marking_fp_px": (p & mark).sum().item()}
            if mark_pred is not None:  # Model 3: score the marking output against the marking labels, same region
                mp, mg = mark_pred[i, 0, :h, :w] & valid[i, 0, :h, :w], torch.from_numpy(aux[s]["marking"]).to(DEVICE) & valid[i, 0, :h, :w]
                row.update(m_tp=(mp & mg).sum().item(), m_fp=(mp & ~mg).sum().item(), m_fn=(~mp & mg).sum().item())
            if boundary:
                pn, gn = p.cpu().numpy(), g.cpu().numpy()
                row["bf1_3"], row["bf1_6"] = boundary_f1(pn, gn, 3), boundary_f1(pn, gn, 6)
            rows.append(row)
    tot = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "marking_px", "marking_fp_px")}
    clean = [r for r in rows if r["gt_cov"] == 0 and r["tp"] + r["fn"] == 0]
    summary = {"val_loss": loss_sum / max(n_batches, 1),
               "val_iou_pooled": tot["tp"] / max(tot["tp"] + tot["fp"] + tot["fn"], 1),
               "val_dice_pooled": 2 * tot["tp"] / max(2 * tot["tp"] + tot["fp"] + tot["fn"], 1),
               "val_iou_mean": float(np.nanmean([r["iou"] for r in rows if r["tp"] + r["fn"] > 0])),
               "val_cov_mae": float(np.mean([abs(r["cov_err"]) for r in rows])),
               "val_cov_bias": float(np.mean([r["cov_err"] for r in rows])),
               "val_clean_pred_cov": float(np.mean([r["pred_cov"] for r in clean])) if clean else np.nan,
               "val_marking_fp": tot["marking_fp_px"] / max(tot["marking_px"], 1)}
    if rows and "m_tp" in rows[0]:
        m = {k: sum(r[k] for r in rows) for k in ("m_tp", "m_fp", "m_fn")}
        summary["val_marking_iou_pooled"] = m["m_tp"] / max(m["m_tp"] + m["m_fp"] + m["m_fn"], 1)
    if boundary:
        summary["val_bf1_3"] = float(np.nanmean([r["bf1_3"] for r in rows]))
        summary["val_bf1_6"] = float(np.nanmean([r["bf1_6"] for r in rows]))
    return summary, rows


def make_graffiti_loaders(train_stems, val_stems, cfg):
    """The training loader serves random fixed-size crops. The val loader serves whole frames, batched by size and
    padded the same way as Model 1's."""
    nw = cfg.get("num_workers", 4)
    kw = dict(num_workers=nw, pin_memory=DEVICE == "cuda", persistent_workers=nw > 0)
    train_ds = GraffitiCropDataset(train_stems, cfg, aug=GRAF_AUGS[cfg.get("aug", "base")], seed=cfg["seed"])
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **kw)
    val_dl = aux = None
    if val_stems:
        val_dl = whole_frame_loader(CarDataset(val_stems, target_cls="graffiti"), cfg["val_batch_size"], False, nw)
        aux = load_val_aux(val_dl.dataset.stems, cfg.get("off_car_margin"))
    return train_dl, val_dl, aux


def train_graffiti(cfg=None, train_stems=None, val_stems=None, run_name="graf_r34_baseline", log_every=1, extra=None):
    """Train Model 2 on random crops, score it on whole val frames every epoch, and save it to runs/<run_name>/.
    Returns (model, history, run folder).
    With val_stems, it keeps the weights from the best epoch by cfg.select (pooled val IoU) and stops early after
    `patience` epochs without improvement. Without val_stems, it trains for cfg.stop_epoch (or cfg.epochs) and keeps
    the last weights. The LR schedule always spans cfg.epochs, so stop_epoch=k repeats exactly the first k epochs of a
    full run."""
    cfg = GraffitiConfig.coerce(cfg).to_dict()
    seed_everything(cfg["seed"])
    train_dl, val_dl, aux = make_graffiti_loaders(train_stems, val_stems, cfg)

    model = build_graffiti_model(cfg).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(cfg["warmup_epochs"] * steps_per_epoch, cfg["epochs"] * steps_per_epoch))
    last_epoch = cfg["stop_epoch"] or cfg["epochs"]
    key = cfg["select"]
    print(f"{len(train_dl.dataset)} crops/epoch = {steps_per_epoch} steps of {cfg['batch_size']} | "
          f"val {len(val_dl.dataset) if val_dl else 0} whole frames | select on {key}", flush=True)

    history, best, best_state, best_epoch, bad_epochs = [], -1.0, None, 0, 0
    t_start = time.time()
    for epoch in range(1, last_epoch + 1):
        model.train()
        if cfg["freeze_bn"]:
            freeze_encoder_bn(model)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0, sums, n = time.time(), {"loss": 0.0, "bce": 0.0, "dice": 0.0}, 0
        for imgs, tgts, valid, _ in train_dl:
            imgs, tgts = imgs.to(DEVICE, non_blocking=True), tgts.to(DEVICE, non_blocking=True)
            valid = valid.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, dtype=AMP_DTYPE):
                logits = model(imgs)
            loss, parts = graffiti_loss(logits, tgts, valid, cfg=cfg, return_parts=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step(); sched.step()
            sums["loss"] += loss.item(); sums["bce"] += parts["bce"]; sums["dice"] += parts["dice"]; n += 1

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], **{f"train_{k}": v / n for k, v in sums.items()}}
        if val_dl is not None:
            row.update(evaluate_graffiti(model, val_dl, aux, cfg["threshold"])[0])
        row["epoch_s"] = time.time() - t0
        row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else np.nan
        history.append(row)

        improved = val_dl is not None and row[key] > best
        if improved:
            best, best_epoch, bad_epochs = row[key], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif val_dl is not None:
            bad_epochs += 1
        if epoch % log_every == 0 or improved or epoch == last_epoch:
            msg = f"ep {epoch:3d} | loss {row['train_loss']:.4f} | lr {row['lr']:.1e}"
            if val_dl is not None:
                msg += (f" | val loss {row['val_loss']:.4f} IoU {row['val_iou_pooled']:.4f} "
                        f"cov MAE {row['val_cov_mae']:.2f}pp (bias {row['val_cov_bias']:+.2f}) "
                        f"marking FP {row['val_marking_fp']:.1%}" + (" *" if improved else ""))
            print(msg + f" | {row['epoch_s']:.0f}s {row['peak_mem_gb']:.1f}GB", flush=True)
        if val_dl is not None and cfg["patience"] and bad_epochs >= cfg["patience"]:
            print(f"early stop at epoch {epoch}; best epoch {best_epoch} ({key} {best:.4f})")
            break

    metrics = {"epochs_run": len(history), "train_minutes": (time.time() - t_start) / 60}
    per_frame = None
    if val_dl is not None:
        model.load_state_dict(best_state)
        final, per_frame = evaluate_graffiti(model, val_dl, aux, cfg["threshold"], boundary=True)
        metrics.update(best_epoch=best_epoch, **final)
        print("best:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    out = save_run(run_name, cfg, metrics, model=model, history=history,
                   data={"train": train_stems, "val": val_stems}, extra=extra)
    if per_frame:
        write_rows(out / "val_per_frame.csv", per_frame)
    print(f"saved to {out}")
    return model, history, out


def load_graffiti_model(run, device=DEVICE):
    """Load a trained graffiti model from runs/<run>/, ready for prediction."""
    cfg = load_run(run)["config"]["config"]
    cfg = {k: v for k, v in cfg.items() if k in GraffitiConfig.__dataclass_fields__}
    return load_run(run, build_graffiti_model(cfg, pretrained=False))["model"].to(device).eval()


@torch.no_grad()
def predict_graffiti_prob(model, image):
    """The probability of each output for every pixel, (channels, H, W), for an RGB image (H, W, 3). The whole frame
    is predicted at once."""
    model.eval()
    x, (h, w) = pad_to_multiple(to_tensor_image(image)[None].to(DEVICE))
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, :, :h, :w].cpu().numpy()


def predict_graffiti(model, image, threshold=0.5):
    """The predicted mask for each output: {"graffiti": mask}, plus "marking" for Model 3."""
    return {c: p > threshold for c, p in zip(MODEL3_CHANNELS, predict_graffiti_prob(model, image))}


def graffiti_frame_stats(prob, gt, t):
    """One frame's pixel counts and coverage at threshold t. gt holds the "graffiti", "train_car" and "marking"
    masks, and optionally "care", in which case only that region is scored. Coverage uses the labeled car mask."""
    p, g, car = prob > t, gt["graffiti"], gt["train_car"]
    if "care" in gt:
        p, g = p & gt["care"], g & gt["care"]
    mark = gt["marking"] & ~g
    tp, fp, fn = _counts(p, g)
    n_car = max(int(car.sum()), 1)
    gt_cov, pred_cov = 100.0 * (g & car).sum() / n_car, 100.0 * (p & car).sum() / n_car
    return {"tp": tp, "fp": fp, "fn": fn, "gt_cov": gt_cov, "pred_cov": pred_cov, "cov_err": pred_cov - gt_cov,
            "marking_px": int(mark.sum()), "marking_fp_px": int((p & mark).sum())}
