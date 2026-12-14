#!/usr/bin/env python3
"""
Apply corrected Label Studio annotations to the main dataset.

Takes a fresh Label Studio JSON export (the whole project is fine), finds the tasks whose latest annotation differs
from datasets/main/export.json (or the stems you name), copies their annotations into datasets/main/export.json, and
rebuilds build/ (masks + coverage in splits.csv) with `prepare`. Split assignments never change.

Usage (from the project root):
  uv run tools/relabel.py --json path/to/export.json --dry-run     # show what would change
  uv run tools/relabel.py --json path/to/export.json               # all changed tasks
  uv run tools/relabel.py --json path/to/export.json --stems 204 029
"""
import argparse, csv, json, shutil, sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graffiti import data, paths  # noqa: E402
from graffiti.labelstudio import annotation_masks, latest_annotation  # noqa: E402
from graffiti.prepare import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="new Label Studio JSON export")
    ap.add_argument("--stems", nargs="*", help="only update these stems (default: every changed task)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stem_of = {int(r["task_id"]): Path(r["new_name"]).stem for r in csv.DictReader(open(paths.MAIN / "mapping.csv"))}
    raw_path = paths.MAIN / "export.json"
    raw_tasks = json.loads(raw_path.read_text())
    raw_by_id = {t["id"]: t for t in raw_tasks}
    new_by_id = {t["id"]: t for t in json.loads(Path(args.json).read_text())}

    if args.stems:
        id_of = {s: i for i, s in stem_of.items()}
        unknown = [s for s in args.stems if s not in id_of]
        if unknown:
            sys.exit(f"stems not in mapping.csv: {unknown}")
        todo = [id_of[s] for s in args.stems]
    else:
        todo = []
        for tid, t in new_by_id.items():
            if tid not in raw_by_id:
                print(f"  task {tid} is new (not in the main dataset); skipping")
                continue
            if (latest_annotation(t) or {}).get("result") != (latest_annotation(raw_by_id[tid]) or {}).get("result"):
                todo.append(tid)
    if not todo:
        print("no changed tasks found")
        return

    for tid in todo:
        stem = stem_of[tid]
        ann = latest_annotation(new_by_id.get(tid, {}))
        if ann is None:
            sys.exit(f"task {tid} ({stem}) has no annotation in {args.json}")
        h, w = data.frame_size(stem)
        new = annotation_masks(ann, size=(w, h), where=f"task {tid} ({stem})")
        report = []
        for c in ("graffiti", "marking", "train_car"):
            old = data.load_mask(stem, c, shape=(h, w))
            nm = new[c].astype(bool) if c in new else np.zeros((h, w), bool)
            if (old != nm).any():
                report.append(f"{c}: {int(old.sum())} -> {int(nm.sum())} px")
        print(f"{stem} (task {tid}, {data.split_of(stem)}): " + ("; ".join(report) or "masks unchanged"))
        raw_by_id[tid]["annotations"] = new_by_id[tid]["annotations"]

    if args.dry_run:
        print("dry run: nothing written")
        return
    backup = paths.ROOT / "scratch" / f"export.before-relabel-{datetime.now():%Y%m%d-%H%M%S}.json"
    backup.parent.mkdir(exist_ok=True)
    shutil.copy2(raw_path, backup)
    raw_path.write_text(json.dumps(raw_tasks, indent=2))
    print(f"updated {len(todo)} task(s) in {raw_path} (previous version: {backup})")
    prepare()


if __name__ == "__main__":
    main()
