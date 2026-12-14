#!/usr/bin/env python3
"""
Renumber labeled frames to 001.png, 002.png, ... without touching the originals.

Reads the Label Studio export + your images folder and writes:
  <out>/images/001.png ...     copies, numbered in natural frame order
  <out>/export.json            same annotations, image refs pointed at the new names
  <out>/mapping.csv            new_name,original_name,task_id

Originals and Label Studio stay untouched, so future exports still work:
just re-run this on the new export. Numbering is deterministic (sorted by
original frame name), so re-runs give the same numbers.

Usage (for a new main-dataset batch; the output folder must be empty):
  uv run tools/renumber.py --json label-studio-export.json --images original-frames/ --out renumbered
  then merge renumbered/{images, export.json, mapping.csv} into datasets/main/ and run
  `uv run python -m graffiti prepare` (new frames get a stratified split; existing ones keep theirs)
"""
import argparse, csv, json, re, shutil, sys
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def ref_name(src) -> str:
    u = urlparse(str(src))
    qs = parse_qs(u.query)
    path = qs["d"][0] if "d" in qs else u.path
    return Path(unquote(path)).name


def image_key(task):
    d = task["data"]
    return "image" if "image" in d else next(k for k, v in d.items() if isinstance(v, str))


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=1)
    args = ap.parse_args()

    tasks = json.loads(Path(args.json).read_text())
    img_index = {}
    for p in Path(args.images).rglob("*"):
        if p.is_file():
            img_index[p.name] = p
            img_index.setdefault(LS_PREFIX.sub("", p.name, count=1), p)

    pairs, missing = [], []
    for t in tasks:
        name = ref_name(t["data"][image_key(t)])
        img = img_index.get(name) or img_index.get(LS_PREFIX.sub("", name, count=1))
        (pairs if img else missing).append((t, name, img))

    if missing:
        print(f"WARNING: {len(missing)} task(s) have no image file and are skipped:", file=sys.stderr)
        for t, name, _ in missing:
            print(f"  - task {t.get('id')}: {name}", file=sys.stderr)

    pairs.sort(key=lambda x: natural_key(x[1]))
    width = max(3, len(str(args.start + len(pairs) - 1)))

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; delete it or pick another --out so old files don't mix in.")
    (out / "images").mkdir(parents=True)

    new_tasks, rows = [], []
    for i, (t, orig, img) in enumerate(pairs, start=args.start):
        new_name = f"{i:0{width}d}{img.suffix.lower()}"
        shutil.copy2(img, out / "images" / new_name)
        t = json.loads(json.dumps(t))  # deep copy
        key = image_key(t)
        t["data"]["original_image"] = t["data"][key]
        t["data"][key] = new_name
        new_tasks.append(t)
        rows.append((new_name, orig, t.get("id")))

    (out / "export.json").write_text(json.dumps(new_tasks, indent=2))
    with open(out / "mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["new_name", "original_name", "task_id"])
        w.writerows(rows)

    print(f"Wrote {len(pairs)} images ({rows[0][0]} .. {rows[-1][0]}) to {out}")
    print(f"Mapping: {out / 'mapping.csv'}")


if __name__ == "__main__":
    main()