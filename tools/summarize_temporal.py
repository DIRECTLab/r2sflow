#!/usr/bin/env python3
"""One markdown table from tools/eval_temporal.py reports (<dir>/*.json).

Flicker columns are consecutive-frame changes after removing the true motion
(lower is steadier); the reference rows show the floor set by the scene itself
(ground truth) and the raw input. Accuracy is against the sim ground truth.

    python tools/summarize_temporal.py logs/temporal/<run>/eval > logs/temporal/<run>/summary.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(v, nd=3):
    return "—" if v is None or v != v else f"{v:.{nd}f}"


def main() -> None:
    root = Path(sys.argv[1])
    reports = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    if not reports:
        sys.exit(f"no reports in {root}")
    ref = reports[0]["reference"]
    print("| model | method | sim t_chamfer (m) | sim t_unsup | sim t_abs_rel | real t_chamfer (m) | "
          "real t_unsup | sim chamfer to GT (m) | sim abs_rel | real floater | real floor σ (m) | ms/frame |")
    print("|:-|:-|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|")
    g, si, ri = ref["sim ground truth"], ref["sim input"], ref["real input"]
    print(f"| *reference* | sim ground truth | {fmt(g['t_chamfer_m'])} | {fmt(g['t_unsupported'])} | "
          f"{fmt(g['t_abs_rel'])} | | | | | | | |")
    print(f"| *reference* | raw input | {fmt(si['t_chamfer_m'])} | {fmt(si['t_unsupported'])} | "
          f"{fmt(si['t_abs_rel'])} | {fmt(ri['t_chamfer_m'])} | {fmt(ri['t_unsupported'])} | | | "
          f"{fmt(ri.get('floater_frac'), 4)} | {fmt(ri.get('floor_sigma_m'), 4)} | |")
    for r in reports:
        for m, res in r["methods"].items():
            sf, sa, rf, rs = res["sim_flicker"], res["sim_accuracy"], res["real_flicker"], res["real_stats"]
            print(f"| {r['label']} | {m} | {fmt(sf['t_chamfer_m'])} | {fmt(sf['t_unsupported'])} | "
                  f"{fmt(sf['t_abs_rel'])} | {fmt(rf['t_chamfer_m'])} | {fmt(rf['t_unsupported'])} | "
                  f"{fmt(sa['chamfer_m'])} | {fmt(sa['abs_rel'])} | {fmt(rs['floater_frac'], 4)} | "
                  f"{fmt(rs['floor_sigma_m'], 4)} | {res['latency_ms']['mean']:.0f} |")
    print(f"\nReal motion between windows (ICP): median {ref and reports[0]['real_motion']['icp_motion_median_m']:.4f} m.")


if __name__ == "__main__":
    main()
