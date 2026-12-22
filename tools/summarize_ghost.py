#!/usr/bin/env python3
"""Summary tables for scripts/ghost_study.sh -> <out>/summary.md.

One table per arm (dataset x input): every method's removal / keep / recovery /
hallucination / 3D scores (classifier seeds as mean +- std), then removal and keep
by range, published reference numbers, and the benchmark.

    python tools/summarize_ghost.py --out logs/ghost/study
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

COLS = [("removal", "removal"), ("removal_strict", "removal (1 mm)"), ("keep", "keep"),
        ("keep_glass", "keep glass"), ("recovery", "recovery"), ("hallucination", "halluc."),
        ("absrel", "AbsRel"), ("chamfer", "Chamfer m"), ("f1", "F1@10cm")]
RANGE_COLS = ["0-5m", "5-15m", "15-1e+09m"]
PUBLISHED = {
    "ghostfwl": "Published on Ghost-FWL (full waveform input, peak-level test split): Ghost-FWL "
                "removal rate 0.918, MARMOT 0.910, w/o FWL-MAE 0.900 (strict deletion metric).",
}


def ms(vals, digits=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals):.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    lines = []
    for f in sorted(args.out.glob("*/eval/*.json")):
        rep = json.loads(f.read_text())
        arm = f.parent.parent.name
        groups = {}
        for name, r in rep["methods"].items():
            groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(r)
        lines.append(f"## {arm} ({rep['frames']} {rep['split']} frames, input `{rep['arm']}`)\n")
        lines.append("| method | n | " + " | ".join(c for _, c in COLS) + " |")
        lines.append("|:-|-:|" + "-:|" * len(COLS))
        for g, rs in groups.items():
            lines.append(f"| {g} | {len(rs)} | " + " | ".join(
                ms([r.get(k) for r in rs], 4 if k == "hallucination" else 3) for k, _ in COLS) + " |")
        lines.append("")
        lines.append("Removal / keep by range of the strongest return:\n")
        lines.append("| method | " + " | ".join(f"removal {b}" for b in RANGE_COLS) + " | "
                     + " | ".join(f"keep {b}" for b in RANGE_COLS) + " |")
        lines.append("|:-|" + "-:|" * 6)
        for g, rs in groups.items():
            lines.append(f"| {g} | " + " | ".join(ms([r.get(f"removal_{b}") for r in rs]) for b in RANGE_COLS)
                         + " | " + " | ".join(ms([r.get(f"keep_{b}") for r in rs]) for b in RANGE_COLS) + " |")
        lines.append("")
        lines.append(f"Ghost pixels: {rs[0].get('n_removal', '—')}, real pixels: {rs[0].get('n_keep', '—')}, "
                     f"recoverable ghost pixels: {rs[0].get('n_recovery', '—')}.\n")
    for k, v in PUBLISHED.items():
        if any(k in str(f) or "fwl" in str(f) for f in args.out.glob("*/eval/*.json")):
            lines.append(v + "\n")
    benches = sorted(args.out.glob("bench*.md"))  # one per study invocation
    if benches:
        lines += ["## Cost", ""] + [b.read_text() for b in benches]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
