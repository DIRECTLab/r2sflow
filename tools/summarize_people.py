#!/usr/bin/env python3
"""Summary tables for scripts/people_study.sh -> <out>/summary.md.

    1. Human segmentation at 64x1024: person IoU (and precision / recall) of each
       segmenter on each test input, mean +- std over seeds.
    2. Person recall by range, each segmenter on its deployment input and on the shifted
       sensor (l2_harsh).
    3. Do people survive translation (tools/eval_people_flow.py), per resolution.
    4. Resolution vs cost: per grid, the person IoU of the r2sim and sparse pipelines on
       the training sensor and the shifted one, with the measured cost of the real->sim
       student (1 step) and RangeNet21 from bench.md.

    python tools/summarize_people.py --out logs/people/study
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

RES_ORDER = ["64x1024", "64x512", "32x1024", "32x512"]
RANGES = ["0-5m", "5-15m", "15-1e+09m"]
RANGE_NAMES = {"0-5m": "<5 m", "5-15m": "5-15 m", "15-1e+09m": ">15 m"}


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def load_evals(d: Path) -> dict[str, list[dict]]:
    """Seg eval reports grouped by arm (name without the _s<seed> suffix)."""
    groups: dict[str, list[dict]] = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        arm = re.sub(r"_s\d+$", "", r["name"])
        groups.setdefault(arm, []).append(r)
    return groups


def person(r: dict, inp: str, key: str = "iou", pixels: str = "all"):
    x = r["inputs"].get(inp)
    if x is None or pixels not in x:
        return None
    return x[pixels][key].get("person")


def short(inp: str) -> str:
    return re.sub(r"r2sim_new_\d+x\d+(_smoke)?", "r2sim_new", inp)


DEPLOY = {"dense": "dense", "r2sim": "r2sim_new", "sparse": "inj+fill", "dropout": "r2sim_new"}
HARSH = {"dense": "r2sim_new_harsh", "r2sim": "r2sim_new_harsh", "sparse": "inj_harsh+fill",
         "dropout": "r2sim_new_harsh"}


def resolve(r: dict, want: str):
    """Input name in a report matching a short name (r2sim_new -> r2sim_new_64x1024_s1)."""
    for k in r["inputs"]:
        s = short(k).removesuffix("_s1")
        if s == want or k == want:
            return k
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = []

    # 1 + 2: 64x1024 human segmentation
    main_dir = args.out / "seg_64x1024" / "eval"
    if main_dir.exists():
        groups = load_evals(main_dir)
        inputs = []
        for rs in groups.values():
            for k in rs[0]["inputs"]:
                if k not in inputs:
                    inputs.append(k)
        out.append("## Human segmentation, 64x1024 (person IoU over all labelled pixels)\n")
        out.append("Rows: what the segmenter was trained on. Columns: the test input. `harsh` is a sensor "
                   "with 2-3x the artifacts of training (artifacts.py l2_harsh), which no model saw.\n")
        out.append("| trained on | seeds | " + " | ".join(short(i) for i in inputs) + " |")
        out.append("|:-|-:|" + "-:|" * len(inputs))
        for arm, rs in sorted(groups.items()):
            out.append(f"| {arm} | {len(rs)} | " + " | ".join(ms([person(r, i) for r in rs]) for i in inputs) + " |")
        out.append("")
        out.append("### Precision / recall / IoU on the deployment input and on the shifted sensor\n")
        out.append("| pipeline | input | precision | recall | IoU | recall " + " | recall ".join(RANGE_NAMES.values())
                   + " |")
        out.append("|:-|:-|-:|-:|-:|-:|-:|-:|")
        for arm, rs in sorted(groups.items()):
            for want in (DEPLOY.get(arm), HARSH.get(arm)):
                if want is None:
                    continue
                k = resolve(rs[0], want)
                if k is None:
                    continue
                cells = [ms([person(r, k, "precision") for r in rs]), ms([person(r, k, "recall") for r in rs]),
                         ms([person(r, k) for r in rs])]
                cells += [ms([person(r, k, "recall", f"all_{b}") for r in rs]) for b in RANGES]
                out.append(f"| {arm} | {short(k)} | " + " | ".join(cells) + " |")
        out.append("")

    # 3: flow eval
    fe = args.out / "flow_eval"
    if fe.exists():
        out.append("## Do people survive translation? (test frames, ground-truth person pixels)\n")
        out.append("recall: return within 5% + 10 cm of the person; erased: a return behind the person "
                   "(seen through); phantom: a return in front of a static surface.\n")
        out.append("| grid | input | person recall | erased | missing | " + " | ".join(RANGE_NAMES.values())
                   + " | static recall | static phantom |")
        out.append("|:-|:-|-:|-:|-:|-:|-:|-:|-:|-:|")
        for R in RES_ORDER:
            f = fe / f"{R}.json"
            if not f.exists():
                continue
            rep = json.loads(f.read_text())
            for kind, row in rep["inputs"].items():
                out.append(f"| {R} | {short(kind)} | {row['person_recall']:.3f} | {row['person_erased']:.3f} | "
                           f"{row['person_missing']:.3f} | "
                           + " | ".join(f"{row['person_recall_' + b.replace('15-1e+09m', '15-1e+09m')]:.3f}"
                                        for b in ["0-5m", "5-15m", "15-1e+09m"])
                           + f" | {row['static_recall']:.3f} | {row['static_phantom']:.4f} |")
        out.append("")

    # 4: resolution vs cost
    bench = {}
    bf = args.out / "bench.md"
    if bf.exists():
        for line in bf.read_text().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 10 and cells[0] and not cells[0].startswith((":", "model")):
                bench[cells[0]] = {"res": cells[1], "params": cells[5], "peak": cells[7], "b1": cells[8],
                                   "b16": cells[9]}
    rows = []
    for R in RES_ORDER:
        d = args.out / f"seg_{R}" / "eval"
        if not d.exists():
            continue
        g = load_evals(d)

        def iou(arm, want):
            rs = g.get(arm)
            if not rs:
                return "—"
            k = resolve(rs[0], want)
            return ms([person(r, k) for r in rs]) if k else "—"

        st, rn = bench.get(f"student_{R}", {}), bench.get(f"rangenet21_{R}", {})
        try:
            total = f"{float(st['b16']) + float(rn['b16']):.2f}"
        except (KeyError, ValueError):
            total = "—"
        rows.append(f"| {R} | {iou('r2sim', 'r2sim_new')} | {iou('r2sim', 'r2sim_new_harsh')} | "
                    f"{iou('sparse', 'inj+fill')} | {iou('sparse', 'inj_harsh+fill')} | {st.get('b16', '—')} | "
                    f"{rn.get('b16', '—')} | {total} | {st.get('peak', '—')} |")
    if rows:
        out.append("## Resolution vs cost (person IoU; cost per scan, batch-16 ms/sample on the cluster GPU)\n")
        out.append("The 1-step real->sim student and RangeNet21 run once per scan. Batch-16 per-sample time "
                   "is the proxy for a compute-bound Jetson (the 64x1024 teacher measured 250 ms there).\n")
        out.append("| grid | r2sim pipeline | r2sim, harsh sensor | sparse + fill | sparse, harsh sensor "
                   "| student ms | RangeNet21 ms | total ms | student peak MB |")
        out.append("|:-|-:|-:|-:|-:|-:|-:|-:|-:|")
        out += rows
        out.append("")
    if bf.exists():
        out.append("## Benchmark\n")
        out.append(bf.read_text())

    (args.out / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
