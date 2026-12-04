#!/usr/bin/env python3
"""Per-pair sensor poses and previous-frame links for a dense-grid pair dir.

tools/make_render_pairs.py --target grid writes one pair per L2 window (stride 1),
so consecutive pairs of an episode are consecutive sensor frames. This adds
`<pairs>/temporal.npz`, aligned with frames.json:

    pose   (N, 4, 4) float64  L2 sensor -> world at the window's t_ref (sensor frame)
    prev   (N,) int64         index of the previous frame of the same episode, -1 if none
                              (first frame, or a gap longer than --max-gap seconds)
    t_ref  (N,) float64       sim seconds since the episode's first pose

The pose is the replayed base pose (poses.npz, interpolated as replay_poses_l2.py
does) times the L2 mount (offset stored in l2_scans.npz, rotation
make_render_pairs.l2_mount_rotation). r2flow.utils.temporal.grid_transform turns two
poses into the grid-frame transform between their range images.

    python tools/make_temporal_index.py --pairs <pair dir> \\
        --replay-dir r2flow/data/rosbags/simulated_l2_grid_replay
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_render_pairs import Trajectory, l2_mount_rotation  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--replay-dir", type=Path, default=Path("r2flow/data/rosbags/simulated_l2_grid_replay"))
    p.add_argument("--max-gap", type=float, default=0.6, help="seconds; longer gaps break the chain")
    args = p.parse_args(argv)

    frames = json.loads((args.pairs / "frames.json").read_text())
    r_mount = l2_mount_rotation()
    pose = np.zeros((len(frames), 4, 4))
    t_ref = np.array([f["t_ref"] for f in frames])
    prev = np.full(len(frames), -1, dtype=np.int64)
    cache = {}
    last = {}  # episode -> index of its latest frame so far
    order = sorted(range(len(frames)), key=lambda i: (frames[i]["episode"], frames[i]["sim_sample_id"]))
    for i in order:
        ep = frames[i]["episode"]
        if ep not in cache:
            cache[ep] = (Trajectory(args.replay_dir / ep / "poses.npz"),
                         np.load(args.replay_dir / ep / "l2_scans.npz")["mount"].astype(np.float64))
        traj, mount = cache[ep]
        r_b, t_b = traj.at(float(t_ref[i]))
        pose[i] = np.eye(4)
        pose[i, :3, :3], pose[i, :3, 3] = r_b @ r_mount, t_b + r_b @ mount
        j = last.get(ep)
        if j is not None and 0 < t_ref[i] - t_ref[j] <= args.max_gap:
            prev[i] = j
        last[ep] = i
    np.savez(args.pairs / "temporal.npz", pose=pose, prev=prev, t_ref=t_ref)
    steps = np.linalg.norm(pose[prev >= 0, :3, 3] - pose[prev[prev >= 0], :3, 3], axis=1)
    print(f"{len(frames)} frames, {int((prev >= 0).sum())} with a previous frame; "
          f"motion per frame median {np.median(steps):.3f} m, p95 {np.percentile(steps, 95):.3f} m")


if __name__ == "__main__":
    main()
