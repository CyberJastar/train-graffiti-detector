"""Model 1: car segmentation on whole frames (a U-Net with a ResNet-34 encoder).

The car is big and its edges matter, so the model sees each frame whole, at full resolution. Frames vary in size, so
they're batched with frames of a similar size and padded, and the loss ignores the padding.
"""
import math
import time

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .config import AMP_DTYPE, DEVICE, PAD_MULTIPLE, SEED, CarConfig, seed_everything
from .data import (check_encoder_normalization, collate_padded, frame_size, load_image, load_mask, pad_to_multiple,
                   preload, to_tensor_image)
from .metrics import boundary_f1, masked_dice_bce
from .runs import load_run, save_run, write_rows

car_aug = A.Compose([
    A.HorizontalFlip(p=0.5),  # no vertical flips, since rail cars are never upside down
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02, p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.1),
])


class CarDataset(torch.utils.data.Dataset):
    """Whole frames. Each item is (normalized image (3, H, W), 0/1 mask (1, H, W), stem).
    target_cls picks the mask: "train_car" for Model 1, or "graffiti" for scoring Model 2 on whole val frames.
    cache=True loads every frame into memory once (about 9 MB each), so later epochs don't reread the disk."""

    def __init__(self, stems, aug=None, cache=True, target_cls="train_car"):
        self.stems, self.aug, self.target_cls = list(stems), aug, target_cls
        self.cache = preload(sorted(set(self.stems)), [target_cls]) if cache else None

    def __len__(self):
        return len(self.stems)

    def _get(self, s):
        if self.cache is not None:
            img, m = self.cache[s]
            return img, m[self.target_cls]
        img = load_image(s)
        return img, load_mask(s, self.target_cls, shape=img.shape[:2])

    def __getitem__(self, i):
        s = self.stems[i]
        img, mask = self._get(s)
        mask = mask.astype(np.uint8)
        if self.aug is not None:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        return to_tensor_image(img), torch.from_numpy(mask)[None].float(), s


class SizeBucketSampler(torch.utils.data.Sampler):
    """Batches frames of similar size together, so little of each batch is padding.

    Each epoch, frames are sorted by width (with a little random jitter so the batches change between epochs), split
    into batches starting from a random offset, up to batch_size frames (and max_pixels of padded canvas, if given),
    and the batches are shuffled. The same seed and epoch always give the same batches."""

    def __init__(self, sizes, batch_size=4, shuffle=True, seed=SEED, jitter=0.03, max_pixels=None):
        self.sizes = np.asarray(sizes, dtype=np.int64)  # (N, 2) = (h, w), in the same order as the dataset
        self.batch_size, self.shuffle, self.seed = batch_size, shuffle, seed
        self.jitter, self.max_pixels = jitter, max_pixels
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    @staticmethod
    def _canvas(hs, ws, n):
        """Pixels in a padded batch of n frames: every frame is padded to the largest height and width."""
        return math.ceil(max(hs) / PAD_MULTIPLE) * PAD_MULTIPLE * math.ceil(max(ws) / PAD_MULTIPLE) * PAD_MULTIPLE * n

    def batches(self, epoch=None):
        epoch = self.epoch if epoch is None else epoch
        rng = np.random.default_rng([self.seed, epoch])
        key = self.sizes[:, 1].astype(float)
        if self.shuffle and self.jitter:
            key = key * np.exp(rng.normal(0.0, self.jitter, len(key)))
        order = np.argsort(key, kind="stable")
        if self.shuffle:
            order = np.roll(order, -int(rng.integers(self.batch_size)))  # so the same frames aren't always paired

        out, cur = [], []
        for i in order:
            cand = cur + [int(i)]
            too_big = self.max_pixels is not None and len(cur) > 0 and \
                self._canvas(self.sizes[cand, 0], self.sizes[cand, 1], len(cand)) > self.max_pixels
            if len(cand) > self.batch_size or too_big:
                out.append(cur); cur = [int(i)]
            else:
                cur = cand
        if cur:
            out.append(cur)
        if self.shuffle:
            out = [out[j] for j in rng.permutation(len(out))]
        return out

    def __iter__(self):
        batches = self.batches()
        self.epoch += 1  # so the next epoch differs even if set_epoch() isn't called
        return iter(batches)

    def __len__(self):
        return len(self.batches())

    def padding_fraction(self, epoch=None):
        """How much of one epoch's batches is padding, as a fraction."""
        real = canvas = 0
        for b in self.batches(epoch):
            real += int((self.sizes[b, 0] * self.sizes[b, 1]).sum())
            canvas += self._canvas(self.sizes[b, 0], self.sizes[b, 1], len(b))
        return 1 - real / canvas


def whole_frame_loader(dataset, batch_size, shuffle, num_workers):
    """A DataLoader over whole frames, batched by size and padded to a multiple of 32."""
    sampler = SizeBucketSampler([frame_size(s) for s in dataset.stems], batch_size=batch_size, shuffle=shuffle)
    return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_padded, num_workers=num_workers,
                                       pin_memory=DEVICE == "cuda", persistent_workers=num_workers > 0)


def build_car_model(cfg=None, pretrained=True):
    """A U-Net with one output (car), with ImageNet weights in the encoder unless pretrained=False."""
    cfg = CarConfig.coerce(cfg)
    check_encoder_normalization(cfg.encoder)
    return smp.Unet(cfg.encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


def freeze_encoder_bn(model):
    """Keep the encoder's BatchNorm layers on their pretrained ImageNet statistics, which can help with small batches.
    model.train() switches them back to training mode, so call this after every model.train()."""
    n = 0
    for m in model.encoder.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            n += 1
    return n


def lr_lambda(warmup_steps, total_steps):
    """The learning-rate multiplier at each step: a linear warmup, then a cosine decay to 1% of the base LR over the
    whole schedule."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    return f


@torch.no_grad()
def evaluate_car(model, loader, threshold=0.5, boundary=False):
    """Score the car model on whole val frames, with the padding cropped off: IoU, Dice, area error and, if asked,
    boundary F1. Returns (summary, per-frame rows)."""
    model.eval()
    rows, loss_sum, n_batches = [], 0.0, 0
    for imgs, tgts, valid, stems_ in loader:
        imgs, tgts, valid = imgs.to(DEVICE, non_blocking=True), tgts.to(DEVICE), valid.to(DEVICE)
        with torch.autocast(DEVICE, dtype=AMP_DTYPE):
            logits = model(imgs)
        loss_sum += masked_dice_bce(logits, tgts, valid).item(); n_batches += 1
        pred = torch.sigmoid(logits.float()) > threshold
        gt = tgts > 0.5
        for i, s in enumerate(stems_):
            h, w = frame_size(s)
            p, g = pred[i, 0, :h, :w], gt[i, 0, :h, :w]
            tp = (p & g).sum().item(); fp = (p & ~g).sum().item(); fn = (~p & g).sum().item()
            row = {"stem": s, "iou": tp / max(tp + fp + fn, 1), "dice": 2 * tp / max(2 * tp + fp + fn, 1),
                   "area_err_pct": 100.0 * (fp - fn) / max(tp + fn, 1), "tp": tp, "fp": fp, "fn": fn}
            if boundary:
                pn, gn = p.cpu().numpy(), g.cpu().numpy()
                row["bf1_3"], row["bf1_6"] = boundary_f1(pn, gn, 3), boundary_f1(pn, gn, 6)
            rows.append(row)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    summary = {"val_loss": loss_sum / max(n_batches, 1),
               "val_iou": float(np.mean([r["iou"] for r in rows])),
               "val_iou_pooled": tp / max(tp + fp + fn, 1),
               "val_dice": float(np.mean([r["dice"] for r in rows])),
               "val_area_err_abs": float(np.mean([abs(r["area_err_pct"]) for r in rows])),
               "val_area_err_signed": float(np.mean([r["area_err_pct"] for r in rows]))}
    if boundary:
        summary["val_bf1_3"] = float(np.nanmean([r["bf1_3"] for r in rows]))
        summary["val_bf1_6"] = float(np.nanmean([r["bf1_6"] for r in rows]))
    return summary, rows


def make_car_loader(stems_, train, cfg):
    """A whole-frame loader for these frames, with augmentation and shuffling only when training."""
    ds = CarDataset(list(stems_), aug=car_aug if train else None)
    return whole_frame_loader(ds, cfg["batch_size"], train, cfg.get("num_workers", 4))


def train_car(cfg=None, train_stems=None, val_stems=None, run_name="car_r34_baseline", log_every=1, extra=None):
    """Train Model 1 and save it to runs/<run_name>/. Returns (model, history, run folder).
    With val_stems, it keeps the weights from the epoch with the best val IoU and stops early after `patience` epochs
    without improvement. Without val_stems, it trains for cfg.stop_epoch (or cfg.epochs) and keeps the last weights.
    The LR schedule always spans cfg.epochs, so stop_epoch=k repeats exactly the first k epochs of a full run."""
    cfg = CarConfig.coerce(cfg).to_dict()
    seed_everything(cfg["seed"])
    train_dl = make_car_loader(train_stems, True, cfg)
    val_dl = make_car_loader(val_stems, False, cfg) if val_stems else None

    model = build_car_model(cfg).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_dl.batch_sampler)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(cfg["warmup_epochs"] * steps_per_epoch, cfg["epochs"] * steps_per_epoch))
    last_epoch = cfg["stop_epoch"] or cfg["epochs"]

    history, best, best_state, best_epoch, bad_epochs = [], -1.0, None, 0, 0
    t_start = time.time()
    for epoch in range(1, last_epoch + 1):
        model.train()
        if cfg["freeze_bn"]:
            freeze_encoder_bn(model)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0, sums, n = time.time(), {"loss": 0.0, "bce": 0.0, "dice": 0.0}, 0
        train_dl.batch_sampler.set_epoch(epoch)
        for imgs, tgts, valid, _ in train_dl:
            imgs, tgts, valid = (x.to(DEVICE, non_blocking=True) for x in (imgs, tgts, valid))
            with torch.autocast(DEVICE, dtype=AMP_DTYPE):
                logits = model(imgs)
            loss, parts = masked_dice_bce(logits, tgts, valid, return_parts=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step(); sched.step()
            sums["loss"] += loss.item(); sums["bce"] += parts["bce"]; sums["dice"] += parts["dice"]; n += 1

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], **{f"train_{k}": v / n for k, v in sums.items()}}
        if val_dl is not None:
            row.update(evaluate_car(model, val_dl, cfg["threshold"])[0])
        row["epoch_s"] = time.time() - t0
        row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else np.nan
        history.append(row)

        improved = val_dl is not None and row["val_iou"] > best
        if improved:
            best, best_epoch, bad_epochs = row["val_iou"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif val_dl is not None:
            bad_epochs += 1
        if epoch % log_every == 0 or improved or epoch == last_epoch:
            msg = f"ep {epoch:3d} | loss {row['train_loss']:.4f} | lr {row['lr']:.1e}"
            if val_dl is not None:
                msg += (f" | val loss {row['val_loss']:.4f} IoU {row['val_iou']:.4f} "
                        f"area err {row['val_area_err_abs']:.2f}%" + (" *" if improved else ""))
            print(msg + f" | {row['epoch_s']:.0f}s {row['peak_mem_gb']:.1f}GB", flush=True)
        if val_dl is not None and cfg["patience"] and bad_epochs >= cfg["patience"]:
            print(f"early stop at epoch {epoch}; best epoch {best_epoch} (val IoU {best:.4f})")
            break

    metrics = {"epochs_run": len(history), "train_minutes": (time.time() - t_start) / 60}
    per_frame = None
    if val_dl is not None:
        model.load_state_dict(best_state)
        final, per_frame = evaluate_car(model, val_dl, cfg["threshold"], boundary=True)
        metrics.update(best_epoch=best_epoch, **final)
        print("best:", {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    out = save_run(run_name, cfg, metrics, model=model, history=history,
                   data={"train": train_stems, "val": val_stems}, extra=extra)
    if per_frame:
        write_rows(out / "val_per_frame.csv", per_frame)
    print(f"saved to {out}")
    return model, history, out


def load_car_model(run, device=DEVICE):
    """Load a trained car model from runs/<run>/, ready for prediction."""
    cfg = load_run(run)["config"]["config"]
    return load_run(run, build_car_model({k: v for k, v in cfg.items() if k in CarConfig.__dataclass_fields__},
                                         pretrained=False))["model"].to(device).eval()


@torch.no_grad()
def predict_car_prob(model, image):
    """The car probability of every pixel (H, W) for an RGB image (H, W, 3), predicted on the whole frame at once."""
    model.eval()
    x, (h, w) = pad_to_multiple(to_tensor_image(image)[None].to(DEVICE))
    with torch.autocast(DEVICE, dtype=AMP_DTYPE):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, 0, :h, :w].cpu().numpy()


def predict_car(model, image, threshold=0.5):
    """The predicted car mask (H, W) for an RGB image."""
    return predict_car_prob(model, image) > threshold
