"""Copy-paste synthetic frames for training Model 2: more graffiti examples without more labeling.

Graffiti pieces are cut out of train frames using their masks and blended onto other train cars, and the pasted area
becomes the new label. Only train frames are used, so nothing from val or test leaks in.

The frames are written to build/synthetic/ and reused as long as SYN_CFG and the train labels haven't changed.
SYN_ID, a hash of SYN_CFG, goes into run names (for example graf_r34_syn811232_s124), so changing the settings
gives the runs a new name instead of reusing old ones.
"""
import csv
import hashlib
import json
import shutil
import time

import cv2
import numpy as np

from . import paths
from .data import labels_fingerprint, load_image, load_mask, load_masks, split_of

SYN_CFG = dict(
    n_frames=106,  # with the 212 real train frames, a third of the training set is synthetic
    pieces_per_frame=(1, 3),
    # Where pieces go, weighted toward the model's blind spots: high on the car, on the sill, and faint
    modes={"high": 0.35, "sill": 0.25, "faint": 0.25, "anywhere": 0.15},
    high_band=(0.05, 0.40), high_max_h=0.30,  # piece center / max piece height, as fractions of the car height
    sill_band=(0.78, 0.95), sill_max_h=0.18, sill_max_area=0.02,  # sill pieces: tags < 2% of their source car
    any_max_h=0.60,
    scale_jitter=(0.7, 1.25),  # on top of matching the source car's height to the target car's
    opacity=(0.85, 1.0), faint_opacity=(0.5, 0.75),  # below ~0.5 a pasted tag is barely visible but still labeled
    feather_sigma=(0.8, 2.0),
    paint_threshold=45,  # RGB distance from the source car color at which a pixel counts as fully paint
    hole_alpha=0.0,  # alpha inside the envelope where there's no paint (letter holes show the target car)
    min_paint=0.5,  # mean paint alpha a piece needs after trimming its label
    label_margin=7,  # px: the pasted label = envelope ∩ (visible paint grown by this much, holes filled)
    # How textured the bare car around a piece can be (mean high-frequency luma). Perforated autorack panels score
    # about 10-13 and plain boxcars, hoppers and tanks 2-6. Above this, the source car's texture would be pasted too.
    max_bg_texture=8,
    # Only tags and small pieces, since big pieces carry the most of their source car's background with them
    min_piece_px=1500, max_piece_frac=0.06, min_on_car=0.9,
    max_bg_color_diff=35,  # RGB distance between the source car around a piece and the target car under the paste,
                           # so leftover source background (letter holes, rims) matches the target car
    car_inset=5, marking_clearance=10, max_graffiti_overlap=0.2,
    seed=0,
)
SYN_ID = hashlib.sha1(json.dumps(SYN_CFG, sort_keys=True).encode()).hexdigest()[:6]  # goes into run names
LUMA = np.array([0.299, 0.587, 0.114], np.float32)  # RGB weights for brightness


# ---- the bank of pieces to paste ----
def _disk(r):
    """A round kernel of radius r, for growing and shrinking masks."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _car_extent(car):
    """The car's vertical and horizontal extent, ignoring the outermost 1% of pixels on each side."""
    ys, xs = np.nonzero(car)
    return np.percentile(ys, [1, 99]), np.percentile(xs, [1, 99])


def build_piece_bank(src_stems, cfg=SYN_CFG):
    """Cut out the graffiti pieces worth pasting from train frames. A piece is one connected blob of the graffiti mask,
    and it's kept only if it sits on its car, on a plain background, with enough visible paint."""
    assert all(split_of(s) == "train" for s in src_stems), "pieces must come from train frames only"
    bank = []
    for s in src_stems:
        img = load_image(s)
        m = load_masks(s, ["graffiti", "train_car", "marking"], shape=img.shape[:2])
        g, car, mk = m["graffiti"], m["train_car"], m["marking"]
        if not g.any():
            continue
        (top, bot), _ = _car_extent(car)
        car_px = int(car.sum())
        n, lab, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, h, a = (int(v) for v in st[k])
            comp = lab[y:y + h, x:x + w] == k
            if a < cfg["min_piece_px"] or a > cfg["max_piece_frac"] * car_px or car[y:y + h, x:x + w][comp].mean() < cfg["min_on_car"]:
                continue
            # The source car's color: the bare car (no graffiti) within 25 px of the piece
            y0, y1, x0, x1 = max(y - 25, 0), min(y + h + 25, img.shape[0]), max(x - 25, 0), min(x + w + 25, img.shape[1])
            bare = car[y0:y1, x0:x1] & ~g[y0:y1, x0:x1]
            if bare.sum() < 200:
                continue
            luma = img[y0:y1, x0:x1].astype(np.float32) @ LUMA
            if np.abs(luma - cv2.GaussianBlur(luma, (0, 0), 2))[bare].mean() > cfg["max_bg_texture"]:
                continue  # a textured car (like perforated autorack panels), whose texture would be pasted too
            bg = np.median(img[y0:y1, x0:x1][bare].astype(np.float32), 0)
            patch = img[y:y + h, x:x + w]
            paint = np.clip(np.linalg.norm(patch.astype(np.float32) - bg, axis=2) / cfg["paint_threshold"], 0, 1) * comp
            src_marking = cv2.dilate(mk[y:y + h, x:x + w].astype(np.uint8), _disk(2)).astype(bool)
            paint[src_marking] = 0  # never paste the source car's markings (like stencil text under a piece)
            comp = comp & ~src_marking
            # Trim the label to the visible paint (plus a margin, with holes filled), so bare source car isn't labeled
            near = cv2.dilate((paint >= 0.5).astype(np.uint8), _disk(cfg["label_margin"]))
            cnts, _ = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(near)
            cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
            comp = comp & filled.astype(bool)
            paint = paint * comp
            if comp.sum() < cfg["min_piece_px"] or paint[comp].mean() < cfg["min_paint"]:
                continue  # too little visible paint, like a ghost tag or a low-contrast piece
            bank.append(dict(stem=s, id=f"{s}_c{k}", rgb=patch.copy(), envelope=comp, paint=(paint * 255).astype(np.uint8),
                             bg=bg, bg_luma=float(bg @ LUMA), car_h=float(bot - top), area_frac=a / car_px))
    return bank


# ---- one synthetic frame ----
def _resize_piece(p, scale, flip):
    """Scale a piece (and optionally mirror it). Returns its color, paint opacity and label at the new size."""
    h, w = p["envelope"].shape
    size = (max(int(round(w * scale)), 4), max(int(round(h * scale)), 4))
    rgb = cv2.resize(p["rgb"], size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    paint = cv2.resize(p["paint"], size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    env = cv2.resize(p["envelope"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    if flip:
        rgb, paint, env = rgb[:, ::-1], paint[:, ::-1], env[:, ::-1]
    return rgb, paint, env


def _place(piece, dst, mode, rng, cfg, tries=40):
    """Find a spot on the target car for the piece that fits this mode. A spot has to be fully on the car, clear of
    markings, mostly on bare car, and a similar color to the piece's source car. Returns the placement, or None."""
    (top, bot), (left, right) = dst["extent"]
    car_h = bot - top
    H, W = dst["img"].shape[:2]
    max_h = {"high": cfg["high_max_h"], "sill": cfg["sill_max_h"]}.get(mode, cfg["any_max_h"]) * car_h
    h_src = piece["envelope"].shape[0]
    for _ in range(tries):
        scale = car_h / piece["car_h"] * rng.uniform(*cfg["scale_jitter"])
        scale = min(scale, max_h / h_src)
        flip = bool(rng.random() < 0.5)
        rgb, paint, env = _resize_piece(piece, scale, flip)
        h, w = env.shape
        if env.sum() < 300 or h >= H or w >= W:
            continue
        lo, hi = {"high": cfg["high_band"], "sill": cfg["sill_band"]}.get(mode, (h / 2 / car_h, 1 - h / 2 / car_h))
        if lo >= hi:
            continue
        y0 = int(round(top + rng.uniform(lo, hi) * car_h - h / 2))
        x0 = int(round(rng.uniform(left, right) - w / 2))
        if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W:
            continue
        win = (slice(y0, y0 + h), slice(x0, x0 + w))
        n = env.sum()
        if (env & ~dst["car_in"][win]).any():  # must be entirely on the car
            continue
        if (env & dst["marking_near"][win]).any():  # must stay clear of markings
            continue
        if (env & dst["graffiti"][win]).sum() > cfg["max_graffiti_overlap"] * n:  # must be mostly on bare car
            continue
        bare = dst["car_in"][win] & ~dst["graffiti"][win]
        if bare.sum() < 50 or np.linalg.norm(np.median(dst["img"][win][bare].astype(np.float32), 0) - piece["bg"]) > cfg["max_bg_color_diff"]:
            continue  # the colors differ too much, so leftover source background would show
        return dict(win=win, rgb=rgb, paint=paint, env=env, scale=scale, flip=flip)
    return None


def _composite(dst, pl, piece, opacity, rng, cfg):
    """Blend the piece into the target image, in place, so it looks painted on: its brightness is matched to the target
    car, the car's own shading (ribs, dirt, shadows) shows through, and the edges are feathered."""
    win, env = pl["win"], pl["env"]
    region = dst["img"][win].astype(np.float32)
    luma = region @ LUMA
    gain = float(np.clip(((np.median(luma[env]) + 10) / (piece["bg_luma"] + 10)) ** 0.5, 0.7, 1.3))
    shade = np.clip(luma / (cv2.GaussianBlur(luma, (0, 0), 12) + 1), 0.7, 1.3) ** 0.8  # the target car's local shading
    color = pl["rgb"].astype(np.float32) * gain * shade[..., None]
    a = ((cfg["hole_alpha"] + (1 - cfg["hole_alpha"]) * pl["paint"]) * env).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(*cfg["feather_sigma"]))[..., None] * opacity
    dst["img"][win] = np.clip(region * (1 - a) + color * a, 0, 255).astype(np.uint8)


def make_synthetic_frame(dst_stem, bank, rng, cfg=SYN_CFG):
    """Paste 1-3 pieces from other train frames onto the car in dst_stem. Returns (image, masks, what was pasted)."""
    img = load_image(dst_stem)
    m = load_masks(dst_stem, ["graffiti", "train_car", "marking"], shape=img.shape[:2])
    car = m["train_car"]
    dst = dict(img=img.copy(), graffiti=m["graffiti"].copy(), marking=m["marking"].copy(), extent=_car_extent(car),
               car_in=cv2.erode(car.astype(np.uint8), _disk(cfg["car_inset"])).astype(bool),
               marking_near=cv2.dilate(m["marking"].astype(np.uint8), _disk(cfg["marking_clearance"])).astype(bool))
    modes = list(cfg["modes"]); p = np.array([cfg["modes"][k] for k in modes]); p /= p.sum()
    # Candidate pieces come from other frames whose car is roughly this car's color (_place checks the exact spot)
    car_color = np.median(img[car & ~m["graffiti"]].astype(np.float32), 0) if (car & ~m["graffiti"]).any() else np.zeros(3)
    others = [b for b in bank if b["stem"] != dst_stem and np.linalg.norm(b["bg"] - car_color) < 2 * cfg["max_bg_color_diff"]]
    if not others:
        return dst["img"], {"graffiti": dst["graffiti"], "train_car": car, "marking": dst["marking"]}, []
    tags = [b for b in others if b["area_frac"] < cfg["sill_max_area"]]
    pastes = []
    for _ in range(int(rng.integers(cfg["pieces_per_frame"][0], cfg["pieces_per_frame"][1] + 1))):
        mode = modes[rng.choice(len(modes), p=p)]
        pool = tags if mode == "sill" and tags else others
        piece = pool[int(rng.integers(len(pool)))]
        pl = _place(piece, dst, mode, rng, cfg)
        if pl is None:
            continue
        opacity = float(rng.uniform(*cfg["faint_opacity" if mode == "faint" else "opacity"]))
        _composite(dst, pl, piece, opacity, rng, cfg)
        dst["graffiti"][pl["win"]] |= pl["env"]
        dst["marking"][pl["win"]] &= ~pl["env"]
        ys, xs = pl["win"]
        pastes.append(dict(dst=dst_stem, src=piece["id"], mode=mode, scale=round(pl["scale"], 3), flip=pl["flip"],
                           opacity=round(opacity, 3), y0=ys.start, x0=xs.start, h=ys.stop - ys.start, w=xs.stop - xs.start))
    return dst["img"], {"graffiti": dst["graffiti"], "train_car": car, "marking": dst["marking"]}, pastes


# ---- the whole set ----
def generate_synthetic(train_stems, cfg=SYN_CFG, overwrite=False):
    """Make cfg["n_frames"] synthetic frames in build/synthetic/ and return their stems.
    An existing set made with the same settings and train labels is reused; otherwise it's deleted and remade."""
    key = json.loads(json.dumps({"cfg": cfg, "train_labels": labels_fingerprint(train_stems)}))
    if not overwrite and (paths.SYNTHETIC / "config.json").exists() and json.loads((paths.SYNTHETIC / "config.json").read_text()) == key:
        out = [r["stem"] for r in csv.DictReader(open(paths.SYNTHETIC / "frames.csv"))]
        print(f"reusing {len(out)} synthetic frames in {paths.SYNTHETIC}/ (same config and train labels)")
        return out
    if paths.SYNTHETIC.exists():
        shutil.rmtree(paths.SYNTHETIC)
    (paths.SYNTHETIC / "images").mkdir(parents=True); (paths.SYNTHETIC / "masks").mkdir()
    rng = np.random.default_rng(cfg["seed"])
    t0 = time.time()
    bank = build_piece_bank(sorted(train_stems), cfg)
    print(f"piece bank: {len(bank)} pieces from {len({b['stem'] for b in bank})} train frames "
          f"({sum(b['area_frac'] < cfg['sill_max_area'] for b in bank)} small enough for sill pastes) | {time.time() - t0:.0f}s")
    targets = [str(s) for s in rng.permutation(sorted(train_stems))]
    frames, pastes, attempt = [], [], 0
    while len(frames) < cfg["n_frames"] and attempt < 3 * cfg["n_frames"]:
        d = targets[attempt % len(targets)]; attempt += 1
        img, masks, ps = make_synthetic_frame(d, bank, rng, cfg)
        if not ps:
            continue
        stem = f"syn_{len(frames):03d}"
        cv2.imwrite(str(paths.SYNTHETIC / "images" / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        for c, mk in masks.items():
            cv2.imwrite(str(paths.SYNTHETIC / "masks" / f"{stem}__{c}.png"), mk.astype(np.uint8) * 255)
        car_px = max(int(masks["train_car"].sum()), 1)
        before = load_mask(d, "graffiti", shape=img.shape[:2])
        frames.append(dict(stem=stem, dst=d, n_pastes=len(ps),
                           cov_before=round(100 * (before & masks["train_car"]).sum() / car_px, 3),
                           cov_after=round(100 * (masks["graffiti"] & masks["train_car"]).sum() / car_px, 3)))
        pastes += [dict(stem=stem, **p) for p in ps]
    for name, rows in (("frames.csv", frames), ("pastes.csv", pastes)):
        with open(paths.SYNTHETIC / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (paths.SYNTHETIC / "config.json").write_text(json.dumps(key, indent=2) + "\n")
    print(f"wrote {len(frames)} synthetic frames ({len(pastes)} pieces) to {paths.SYNTHETIC}/ in {time.time() - t0:.0f}s")
    return [f["stem"] for f in frames]


def synthetic_examples_figure(n_extra=2):
    """A figure for checking the synthetic frames by eye: one example per paste mode, plus n_extra more. Each shows the
    target frame before, after (with the pasted label outlined) and a zoom on the paste."""
    import matplotlib.pyplot as plt
    frames_ = list(csv.DictReader(open(paths.SYNTHETIC / "frames.csv")))
    pastes = list(csv.DictReader(open(paths.SYNTHETIC / "pastes.csv")))
    print(f"{len(frames_)} synthetic frames, {len(pastes)} pasted pieces | by mode: "
          + ", ".join(f"{k} {sum(p['mode'] == k for p in pastes)}" for k in SYN_CFG["modes"]))
    print(f"labeled coverage per frame: {np.mean([float(f['cov_before']) for f in frames_]):.1f}% before → "
          f"{np.mean([float(f['cov_after']) for f in frames_]):.1f}% after pasting")
    show = []
    for k in SYN_CFG["modes"]:
        show += [p for p in pastes if p["mode"] == k and p["stem"] not in {q["stem"] for q in show}][:1]
    show += [p for p in pastes[::max(len(pastes) // 7, 1)] if p["stem"] not in {q["stem"] for q in show}][:n_extra]
    fig, axes = plt.subplots(len(show), 3, figsize=(20, 3.8 * len(show)), gridspec_kw={"width_ratios": [2, 2, 1]}, squeeze=False)
    for row, p in zip(axes, show):
        before, after = load_image(p["dst"]), load_image(p["stem"])
        added = load_mask(p["stem"], "graffiti") & ~load_mask(p["dst"], "graffiti", shape=before.shape[:2])
        cnts, _ = cv2.findContours(added.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outlined = after.copy()
        cv2.drawContours(outlined, cnts, -1, (255, 0, 255), max(2, after.shape[1] // 700))
        y0, x0, h, w = (int(p[k]) for k in ("y0", "x0", "h", "w"))
        pad = max(h, w) // 3
        zoom = after[max(y0 - pad, 0):y0 + h + pad, max(x0 - pad, 0):x0 + w + pad]
        row[0].imshow(before); row[0].set_title(f"target frame {p['dst']} (train), before", fontsize=9)
        row[1].imshow(outlined); row[1].set_title(f"{p['stem']} | mode {p['mode']} | magenta = pasted (labeled graffiti)", fontsize=9)
        row[2].imshow(zoom); row[2].set_title(f"zoom | piece {p['src']} ×{float(p['scale']):.2f}, opacity {float(p['opacity']):.2f}", fontsize=9)
        for a in row:
            a.axis("off")
    fig.tight_layout()
    return fig
