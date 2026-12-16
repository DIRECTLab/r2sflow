#!/usr/bin/env python3
"""Markdown tables from tools/eval_seg.py reports (<dir>/*.json).

Runs with the same training configuration (inputs, backbone, initialisation) are
averaged over seeds (mean ± std). Scores are mIoU
over the coarse navigation classes on the held-out sim episodes:

- "all" counts every pixel with a ground-truth label, so an input without a
  return at a pixel counts as a miss;
- "input" counts only pixels where the raw pseudo-real scan has a return.

    python tools/summarize_seg.py logs/seg/<run>/eval > logs/seg/<run>/summary.md
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    return f"{np.mean(vals):.3f}" + (f" ± {np.std(vals):.3f}" if len(vals) > 1 else "")


def main() -> None:
    root = Path(sys.argv[1])
    reports = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    if not reports:
        sys.exit(f"no reports in {root}")
    # Seeds of one configuration: same training inputs, backbone and initialisation.
    by_cfg = defaultdict(list)
    for r in reports:
        a = r["train_args"]
        by_cfg[(tuple(a["inputs"]), a["backbone"], a["pretrained"], a["iters"])].append(r)
    groups = {}
    for rs in by_cfg.values():
        name = re.sub(r"_s\d+$", "", rs[0]["name"]) if len(rs) > 1 else rs[0]["name"]
        groups[name] = rs
    inputs = list(reports[0]["inputs"])
    classes = list(reports[0]["inputs"][inputs[0]]["all"]["iou"])

    for key, title in (("all", "mIoU over every labelled pixel"), ("input", "mIoU over pixels where the raw input has a return")):
        print(f"### {title}\n")
        print("| model (trained on) | seeds | " + " | ".join(inputs) + " |")
        print("|:-|-:|" + "-:|" * len(inputs))
        for g, rs in groups.items():
            cells = [fmt([r["inputs"][i][key]["miou"] for r in rs if i in r["inputs"]]) for i in inputs]
            print(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
        print()

    print("### Per-class IoU (every labelled pixel), each model on its own deployment input\n")
    deploy = {"dense": "dense", "sparse": "inj+fill"}
    print("| model | input | " + " | ".join(classes) + " | range <5 m | 5-15 m | >15 m |")
    print("|:-|:-|" + "-:|" * (len(classes) + 3))
    for g, rs in groups.items():
        for inp in dict.fromkeys([deploy.get(g.split("_")[0], "r2sim_b64_s1"), "r2sim_b64_s1", "inj+fill"]):
            if inp not in rs[0]["inputs"]:
                continue
            res = [r["inputs"][inp] for r in rs]
            cls = [fmt([x["all"]["iou"][c] for x in res]) for c in classes]
            bins = sorted((k for k in res[0] if k.startswith("all_")), key=lambda k: float(k[4:].split("-")[0]))
            rng = [fmt([x[k]["miou"] for x in res]) for k in bins]
            print(f"| {g} | {inp} | " + " | ".join(cls) + " | " + " | ".join(rng) + " |")


if __name__ == "__main__":
    main()
