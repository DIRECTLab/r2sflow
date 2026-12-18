#!/usr/bin/env python3
"""Merge pair directories (tools/make_render_pairs.py) into one, with symlinks.

Every tool that reads a pair directory (train.py --data_dir, make_reflow_data.py,
train_seg.py, eval_seg.py) then trains or evaluates on the union unchanged. Files of
input i are linked as <prefix_i><name>, and their sim_sample_id is offset by
i * 10_000_000, so ids and names stay unique. labels/*.npy and seg_inputs/*/*.npy are
linked too (a seg_inputs kind only if every input has it), and labels/stats.json gets
the pixel-weighted class shares of the inputs.

    python tools/merge_pairs.py --out r2flow/data/go2w_pseudoreal/union \\
        r2flow/data/go2w_pseudoreal/20261203T143749/ghost r2flow/data/go2w_pseudoreal/people/ghost
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ID_OFFSET = 10_000_000


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefixes", nargs="*", default=None, help="default: a_, b_, c_, ...")
    args = p.parse_args()
    prefixes = args.prefixes or [f"{chr(ord('a') + i)}_" for i in range(len(args.inputs))]
    assert len(prefixes) == len(args.inputs)

    out = args.out
    (out / "labels").mkdir(parents=True, exist_ok=True)
    kinds = None
    for d in args.inputs:
        have = {k.name for k in (d / "seg_inputs").iterdir()} if (d / "seg_inputs").exists() else set()
        kinds = have if kinds is None else kinds & have
    for k in kinds:
        (out / "seg_inputs" / k).mkdir(parents=True, exist_ok=True)

    frames, share_sum, pixels, has_labels = [], {}, 0, True
    for i, (d, pre) in enumerate(zip(args.inputs, prefixes)):
        src_frames = json.loads((d / "frames.json").read_text())
        for f in src_frames:
            stem = Path(f["file_name"]).stem
            g = dict(f, file_name=pre + f["file_name"], sim_sample_id=f["sim_sample_id"] + i * ID_OFFSET,
                     source=str(d))
            frames.append(g)
            link(d / f["file_name"], out / g["file_name"])
            if (d / "labels" / f"{stem}.npy").exists():
                link(d / "labels" / f"{stem}.npy", out / "labels" / f"{pre}{stem}.npy")
            for k in kinds:
                link(d / "seg_inputs" / k / f"{stem}.npy", out / "seg_inputs" / k / f"{pre}{stem}.npy")
        st = d / "labels" / "stats.json"
        if st.exists():
            s = json.loads(st.read_text())
            n = len(src_frames)
            for c, v in s["pixel_share"].items():
                share_sum[c] = share_sum.get(c, 0.0) + v * n
            pixels += n
        else:
            has_labels = False
        print(f"{d}: {len(src_frames)} pairs as {pre}*", flush=True)

    (out / "frames.json").write_text(json.dumps(frames, indent=1))
    if has_labels and pixels:
        stats = {"pairs": len(frames), "pixel_share": {c: v / pixels for c, v in share_sum.items()},
                 "merged_from": [str(d) for d in args.inputs]}
        (out / "labels" / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "merge.json").write_text(json.dumps({"inputs": [str(d) for d in args.inputs], "prefixes": prefixes,
                                                "seg_inputs": sorted(kinds)}, indent=1))
    print(f"{out}: {len(frames)} pairs, {sum(f['split'] == 'train' for f in frames)} train; "
          f"seg_inputs {sorted(kinds)}", flush=True)


if __name__ == "__main__":
    main()
