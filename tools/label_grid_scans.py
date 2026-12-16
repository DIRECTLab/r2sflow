#!/usr/bin/env python3
"""Semantic label for every point of the dense-grid replay scans, from the scene mesh.

The RTX lidar's per-ray object ids come back as zero for the hospital scene, so
labels are recovered geometrically instead. The grid scans are noise-free hits on
the scene's own surfaces, and the replay records the exact sensor pose. So each
point is moved into the world frame and given the object of the nearest scene
surface. The surface is sampled densely, with at least one sample per triangle.

Input:
- <replay ep>/grid_scans.npz and poses.npz (lidargen replay_poses_l2.py --target-grid);
- the mesh from tools/export_scene_mesh.py.

Output, next to grid_scans.npz:

    grid_labels.npz   cls (N,) uint8 class (tools/semantic_classes.py), aligned with points
                      obj (N,) int16 object index into objects (-1 = too far from any surface)
                      dist (N,) float16 distance to the nearest surface sample (m)
                      objects (O,) str

    python tools/label_grid_scans.py --mesh logs/seg/hospital_mesh.npz \\
        --replay-dir r2flow/data/rosbags/simulated_l2_grid_replay [--episodes ep0 ep1 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_render_pairs import Trajectory, l2_mount_rotation  # noqa: E402
from semantic_classes import CLASSES, IGNORE, class_of  # noqa: E402


def sample_surface(mesh, spacing: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Points on the mesh about `spacing` apart (at least one per triangle), with their object."""
    v, f = mesh["vertices"].astype(np.float64), mesh["faces"]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.round(area / spacing**2)).astype(np.int64)
    tri = np.repeat(np.arange(len(f)), n)
    first = np.concatenate([[0], np.cumsum(n)[:-1]])
    u, w = rng.random(len(tri)), rng.random(len(tri))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    u[first], w[first] = 1 / 3, 1 / 3  # every triangle keeps its centroid
    pts = a[tri] + u[:, None] * (b - a)[tri] + w[:, None] * (c - a)[tri]
    return pts.astype(np.float32), mesh["face_object"][tri].astype(np.int16)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--replay-dir", type=Path, required=True)
    p.add_argument("--episodes", nargs="*", default=None, help="default: all in episodes.txt")
    p.add_argument("--spacing", type=float, default=0.03, help="surface sample spacing (m)")
    p.add_argument("--max-dist", type=float, default=0.15, help="farther than this from any surface -> ignore")
    p.add_argument("--workers", type=int, default=-1)
    args = p.parse_args()

    mesh = np.load(args.mesh)
    objects = mesh["objects"]
    obj_cls = np.array([class_of(o) for o in objects], np.uint8)
    t0 = time.time()
    pts, pobj = sample_surface(mesh, args.spacing, np.random.default_rng(0))
    tree = cKDTree(pts, leafsize=32, balanced_tree=False, compact_nodes=False)
    print(f"{len(pts)} surface samples ({args.spacing} m), tree built in {time.time() - t0:.0f}s", flush=True)

    eps = args.episodes or (args.replay_dir / "episodes.txt").read_text().split()
    r_mount = l2_mount_rotation()
    report = {}
    for ep in eps:
        d = args.replay_dir / ep
        scans = np.load(d / "grid_scans.npz")
        traj, points, off, times = Trajectory(d / "poses.npz"), scans["points"], scans["offsets"], scans["t"]
        mount = scans["mount"].astype(np.float64)
        obj = np.full(len(points), -1, np.int16)
        dist = np.zeros(len(points), np.float16)
        t1 = time.time()
        for s in range(len(times)):
            sl = slice(off[s], off[s + 1])
            r_b, t_b = traj.at(float(times[s]))
            world = points[sl].astype(np.float64) @ (r_b @ r_mount).T + (t_b + r_b @ mount)
            dd, ii = tree.query(world, k=1, workers=args.workers)
            obj[sl] = np.where(dd <= args.max_dist, pobj[ii], -1)
            dist[sl] = np.minimum(dd, 60000).astype(np.float16)
        cls = np.where(obj >= 0, obj_cls[np.maximum(obj, 0)], IGNORE).astype(np.uint8)
        np.savez(d / "grid_labels.npz", cls=cls, obj=obj, dist=dist, objects=objects)
        df = dist.astype(np.float32)
        hist = np.bincount(cls, minlength=len(CLASSES)) / len(cls)
        report[ep] = dict(points=int(len(cls)), scans=int(len(times)), dist_median_m=float(np.median(df)),
                          dist_p95_m=float(np.percentile(df, 95)), ignored=float((obj < 0).mean()),
                          classes={CLASSES[i]: round(float(hist[i]), 4) for i in range(len(CLASSES))})
        print(f"{ep}: {len(times)} scans {len(cls)} pts in {time.time() - t1:.0f}s; distance median "
              f"{np.median(df) * 100:.1f} cm p95 {np.percentile(df, 95) * 100:.1f} cm; ignored {(obj < 0).mean():.2%}; "
              + " ".join(f"{CLASSES[i]}={hist[i]:.3f}" for i in range(len(CLASSES))), flush=True)
    out = args.replay_dir / "grid_labels_report.json"
    if out.exists():
        report = {**json.loads(out.read_text()), **report}
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
