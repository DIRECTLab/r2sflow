#!/usr/bin/env python3
"""Do people survive real->sim translation? Per-pixel depth agreement on people.

For the test frames of a pair directory with person labels (tools/label_grid_scans.py
on a lidargen --people replay), every input kind in <pairs>/seg_inputs/<kind>
(tools/make_seg_inputs.py: the injected scan `inj`, real->sim outputs `r2sim_*`) is
compared with the dense ground truth depth_sim, on person pixels and static pixels:

    recovered   a return within 5% + 10 cm of the ground truth (the train_seg agreement)
    erased      a return more than that *behind* the ground truth: the model saw through
                the person to the wall
    missing     no return at all
    phantom     on static pixels: a return more than 5% + 10 cm *in front of* the ground
                truth (an invented obstacle)

Person recall is also split by range (<5, 5-15, >15 m). Writes <out>/<name>.json and
prints a markdown table.

    python tools/eval_people_flow.py --pairs <people pairs> --inputs inj r2sim_new_s1 r2sim_old_s1 \\
        --out logs/people/study/flow_eval --name 64x1024
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semantic_classes import PERSON  # noqa: E402

RANGE_BINS = [(0.0, 5.0), (5.0, 15.0), (15.0, 1e9)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--every", type=int, default=1)
    args = p.parse_args()

    frames = [f for f in json.loads((args.pairs / "frames.json").read_text()) if f["split"] == "test"][:: args.every]
    acc = {k: {} for k in args.inputs}

    def add(d, key, v):
        d[key] = d.get(key, 0) + int(v)

    n_person_frames = 0
    for f in frames:
        stem = Path(f["file_name"]).stem
        lab = np.load(args.pairs / "labels" / f"{stem}.npy")
        gt = np.load(args.pairs / f["file_name"])["depth_sim"][0].astype(np.float32)
        person = (lab == PERSON) & (gt > 0)
        static = (lab > 0) & (lab != PERSON) & (gt > 0)
        n_person_frames += bool(person.any())
        tol = 0.05 * gt + 0.10
        for kind in args.inputs:
            pred = np.load(args.pairs / "seg_inputs" / kind / f"{stem}.npy").astype(np.float32)
            has = pred > 0
            close = has & (np.abs(pred - gt) <= tol)
            behind = has & (pred - gt > tol)
            front = has & (gt - pred > tol)
            a = acc[kind]
            add(a, "person", person.sum())
            add(a, "person_recovered", (person & close).sum())
            add(a, "person_erased", (person & behind).sum())
            add(a, "person_missing", (person & ~has).sum())
            add(a, "static", static.sum())
            add(a, "static_recovered", (static & close).sum())
            add(a, "static_phantom", (static & front).sum())
            for lo, hi in RANGE_BINS:
                m = person & (gt >= lo) & (gt < hi)
                add(a, f"person_{lo:g}-{hi:g}m", m.sum())
                add(a, f"person_recovered_{lo:g}-{hi:g}m", (m & close).sum())

    report = {"pairs": str(args.pairs), "test_frames": len(frames), "frames_with_person": n_person_frames,
              "inputs": {}}
    print(f"| {args.name} input | person recall | erased | missing | recall <5 m | 5-15 m | >15 m "
          "| static recall | static phantom |")
    print("|:-|-:|-:|-:|-:|-:|-:|-:|-:|")
    for kind, a in acc.items():
        r = lambda num, den: a[num] / max(a[den], 1)  # noqa: E731
        row = {"person_recall": r("person_recovered", "person"), "person_erased": r("person_erased", "person"),
               "person_missing": r("person_missing", "person"), "static_recall": r("static_recovered", "static"),
               "static_phantom": r("static_phantom", "static"), "person_pixels": a["person"]}
        for lo, hi in RANGE_BINS:
            key = f"{lo:g}-{hi:g}m"
            row[f"person_recall_{key}"] = r(f"person_recovered_{key}", f"person_{key}")
        report["inputs"][kind] = row
        print(f"| {kind} | {row['person_recall']:.3f} | {row['person_erased']:.3f} | {row['person_missing']:.3f} | "
              + " | ".join(f"{row[f'person_recall_{lo:g}-{hi:g}m']:.3f}" for lo, hi in RANGE_BINS)
              + f" | {row['static_recall']:.3f} | {row['static_phantom']:.4f} |", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
