#!/usr/bin/env python3
"""Self-filter mask for the Go2's L2: grid pixels where the robot sees its own body.

The L2 sits on the Go2's head, and parts of the robot (legs, mounts) are 0.5-1 m
away: past the 0.5 m minimum range, so they enter the range image as returns
hovering near the sensor. The sim has no robot body, so the real->sim model has
never seen them and smears them into a near surface.

A body part stays at the same pixels of the sensor frame while the robot moves
through the room. So, over a real bag's *training* windows (the test windows stay
held out), this counts per pixel how often a return is near (< --near m) and above
the floor (> --above m, calibrated floor plane), relative to how often that pixel
has any return. Pixels above --threshold (with at least --min-returns returns) are
the robot; the mask is then dilated by --dilate (rows, cols).

Applying it (lidar_grid.apply_self_mask) drops returns nearer than max_range in
masked pixels, before projection; a far return through a masked pixel is scene
behind the body and stays.

    python tools/make_self_mask.py --out logs/real2sim/self_mask.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lidar_grid  # noqa: E402
from r2flow.utils import artifacts  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", default="go2_common_real")
    p.add_argument("--out", type=Path, default=Path("logs/real2sim/self_mask.npz"))
    p.add_argument("--near", type=float, default=1.0, help="m; also the max_range of the filter")
    p.add_argument("--above", type=float, default=0.10, help="m above the floor plane")
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--min-returns", type=int, default=5)
    p.add_argument("--dilate", type=int, nargs=2, default=(1, 1), help="rows, cols on each side")
    p.add_argument("--every", type=int, default=2, help="use every n-th training window")
    args = p.parse_args(argv)

    root = Path("r2flow/data") / args.real / "dataset"
    frames = [f for f in json.loads((root / "frames.json").read_text()) if f["split"] == "train"][:: args.every]
    grid = lidar_grid.RayGrid(64, 1024, 0.0, -24.0)
    near = np.zeros((grid.height, grid.width))
    ret = np.zeros_like(near)
    for f in frames:
        xyz, _ = lidar_grid.load_scan(root / "velodyne_points" / "data" / f["file_name"])
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r > 0.5) & (r < 30.0)]
        d = grid.project(xyz, np.zeros(len(xyz)), 0.5, 30.0)[..., lidar_grid.CH_DEPTH]
        h = artifacts.floor_height(artifacts.to_xyz(torch.from_numpy(d)[None, None].float()))[0, 0].numpy()
        near += (d > 0) & (d < args.near) & (h > args.above)
        ret += d > 0
    rate = near / np.maximum(ret, 1)
    core = (rate > args.threshold) & (ret >= args.min_returns)
    mask = core.copy()
    dr, dc = args.dilate
    for i in range(-dr, dr + 1):
        for j in range(-dc, dc + 1):
            shifted = np.roll(core, j, axis=1)  # azimuth wraps
            if i > 0:
                shifted = np.pad(shifted[:-i], ((i, 0), (0, 0)))
            elif i < 0:
                shifted = np.pad(shifted[-i:], ((0, -i), (0, 0)))
            mask |= shifted
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, mask=mask, rate=rate.astype(np.float32), max_range=np.float32(args.near),
             threshold=np.float32(args.threshold), num_windows=len(frames))
    covered = (near * mask).sum() / max(near.sum(), 1)
    print(f"{len(frames)} training windows; mask {int(mask.sum())} pixels ({mask.mean():.2%} of the grid), "
          f"covers {covered:.0%} of near-and-above-floor returns, {(ret * mask).sum() / ret.sum():.2%} of all returns")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(14, 5.5))
    ext = [180, -180, -24, 0]
    im = ax[0].imshow(rate, aspect="auto", cmap="magma", vmin=0, vmax=0.6, extent=ext)
    ax[0].set_title(f"share of returns < {args.near} m and > {args.above} m above floor ({len(frames)} training windows)")
    plt.colorbar(im, ax=ax[0])
    ax[1].imshow(mask, aspect="auto", cmap="gray", extent=ext)
    ax[1].set_title(f"self mask (rate > {args.threshold}, dilated {dr}x{dc}): {int(mask.sum())} pixels")
    for a in ax:
        a.set_xlabel("azimuth (deg)")
        a.set_ylabel("elevation (deg)")
    plt.tight_layout()
    plt.savefig(args.out.with_suffix(".png"), dpi=100)


if __name__ == "__main__":
    main()
