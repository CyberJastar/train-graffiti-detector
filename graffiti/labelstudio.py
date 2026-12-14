"""Turn a Label Studio JSON export into one mask per class. Handles polygons, rectangles and brush strokes."""
import math
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

try:
    from label_studio_converter.brush import decode_rle  # Label Studio's own decoder, if it's installed
except ImportError:  # pragma: no cover - the same algorithm, just slower
    class _Bits:
        def __init__(self, data: bytes):
            self.bits = np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))
            self.i = 0

        def read(self, n):
            v = 0
            for b in self.bits[self.i:self.i + n]:
                v = (v << 1) | int(b)
            self.i += n
            return v

    def decode_rle(rle):
        s = _Bits(rle)
        num = s.read(32)
        word_size = s.read(5) + 1
        rle_sizes = [s.read(4) + 1 for _ in range(4)]
        out = np.zeros(num, dtype=np.uint8)
        i = 0
        while i < num:
            x = s.read(1)
            j = i + 1 + s.read(rle_sizes[s.read(2)])
            if x:
                out[i:j] = s.read(word_size)
                i = j
            else:
                while i < j:
                    out[i] = s.read(word_size)
                    i += 1
        return out


def brush_to_mask(value, w, h):
    flat = decode_rle(value["rle"])
    return (flat.reshape(h, w, 4)[:, :, 3] > 0).astype(np.uint8)  # brush strokes are stored in the alpha channel


def polygon_to_mask(points_pct, w, h):
    pts = np.array([[x * w / 100.0, y * h / 100.0] for x, y in points_pct], dtype=np.int32)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m


def rect_points_pct(v):
    """The 4 corners of a Label Studio rectangle, in percent of the image. Rectangles rotate about their top-left."""
    x, y, w, h = v["x"], v["y"], v["width"], v["height"]
    a = math.radians(v.get("rotation", 0) or 0)
    ca, sa = math.cos(a), math.sin(a)
    return [(x + dx * ca - dy * sa, y + dx * sa + dy * ca) for dx, dy in [(0, 0), (w, 0), (w, h), (0, h)]]


def latest_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return anns[-1] if anns else None


def annotation_masks(ann, size=None, where=""):
    """{class: 0/1 mask} for one annotation, merging all of a class's regions into one mask.
    With size=(w, h), checks that every region was drawn on an image of that size, to catch mismatched images."""
    masks = {}
    for r in ann.get("result", []):
        v = r.get("value", {})
        w, h = r.get("original_width"), r.get("original_height")
        if not w or not h:
            continue
        if size is not None and (w, h) != tuple(size):
            raise ValueError(f"{where}: annotation made on {w}x{h}, image is {size[0]}x{size[1]}")
        if v.get("polygonlabels"):
            c, m = v["polygonlabels"][0], polygon_to_mask(v["points"], w, h)
        elif v.get("rectanglelabels"):
            c, m = v["rectanglelabels"][0], polygon_to_mask(rect_points_pct(v), w, h)
        elif v.get("brushlabels"):
            c, m = v["brushlabels"][0], brush_to_mask(v, w, h)
        else:
            continue
        masks[c] = np.maximum(masks.get(c, np.zeros_like(m)), m)
    return masks


def image_basename(task):
    """The image's file name, from however the task refers to it: an upload (/data/upload/3/abc12345-x.png), local
    storage (/data/local-files/?d=path/x.png) or a cloud URL (s3://bucket/x.png)."""
    d = task["data"]
    src = d.get("image") or next(v for v in d.values() if isinstance(v, str))
    u = urlparse(str(src))
    qs = parse_qs(u.query)
    return Path(unquote(qs["d"][0] if "d" in qs else u.path)).name


def find_image(name, index):
    if name in index:
        return index[name]
    tail = name.split("-", 1)[-1]  # Label Studio prefixes uploads with "<hash>-", so also try the original name
    for k, v in index.items():
        if k == tail or k.split("-", 1)[-1] == tail:
            return v
    return None
