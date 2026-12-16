#!/usr/bin/env python3
"""Paired (L2-sim input, rotary-sim target) scans from two renders of the same trajectories.

The hospital episodes were rendered twice along identical robot poses:

* `go2w_nav_sim` (rotary `Example_Rotary`, level mount, dense rings, ~0.8 Hz)
  stores every point of each scan in the `sensor_at_scan` frame. `/tf`
  `map -> sensor_at_scan` in each episode's bag gives that frame's pose.
* `go2w_l2_sim` (Unitree_L2 emulation, ../lidargen replay_poses_l2.py) stores
  z-flipped, grid-projected 0.5 s sweeps. The trajectory comes from `poses.npz`
  (`/state_estimation`), and the mount offset and rotation from `l2_scans.npz`
  and `sensors/unitree_l2.py`.

For each rotary scan, the `--windows` L2 sweeps nearest in time are paired with
it. The rotary points go to `map`, then into the L2 sensor frame at the sweep's
reference time. They are then z-flipped and projected on the same common grid
as the input. So every pair shares one frame and grid, and differs only in sensor
pattern (L2 stripes vs dense rings).

Some target pixels look outside the rotary's elevation band (−24..+11 deg in its
own frame) because the L2 is tilted. There the target is unknown, not empty.
Those pixels are recorded in `valid_sim`. Unless `--unknown keep-empty` is given,
they are filled with the input (`--unknown input`), so the loss there teaches
pass-through instead of deletion.

Output, in the same layout as tools/make_pseudoreal.py and readable by
`train.py --dataset go2w_pseudoreal`:

    <out>/<rot_id>_s<k>.npz   depth_sim (target), depth_pr (input), valid_sim  (1, H, W)
    <out>/frames.json, <out>/stats.json, <out>/figures/

    python tools/make_render_pairs.py --out r2flow/data/go2w_pseudoreal/render-l2-rotary

`--target grid` instead pairs the two sensors that ../lidargen replay_poses_l2.py
--target-grid renders on the same mount at the same time: the L2 (input) and a
noise-free sensor that fires one ray per pixel of the common grid
(sensors/dense_grid.py, target). The few columns that sensor skips are filled
from their neighbours (fill_dead_columns). Windows match tools/sim_l2_to_r2flow.py (2 scans,
stride 1). Input and target share pose, time and frame, so no matching or
transforms are needed, and every pixel is known (valid_sim is all true).

    python tools/make_render_pairs.py --target grid \
        --replay-dir r2flow/data/rosbags/simulated_l2_grid_replay --out <pairs>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lidar_grid  # noqa: E402
from lidar_grid import RayGrid  # noqa: E402

# Must match ../lidargen/src/lidargen/sensors/unitree_l2.py (MOUNT_PITCH_RAD, MOUNT_YAW_RAD).
L2_PITCH = float(np.pi - np.radians(13.4))
L2_YAW = float(np.radians(-123.7))
FLIP = np.array([1.0, 1.0, -1.0])


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def l2_mount_rotation() -> np.ndarray:
    cp, sp = np.cos(L2_PITCH), np.sin(L2_PITCH)
    cy, sy = np.cos(L2_YAW), np.sin(L2_YAW)
    r_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    r_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return r_y @ r_z


def read_scan_poses(bag: Path, map_frame="map", child="sensor_at_scan") -> dict[int, tuple]:
    """stamp_ns -> (R, t) of map -> sensor_at_scan."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    poses = {}
    with AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        con = [c for c in reader.connections if c.topic == "/tf"]
        for c, _, raw in reader.messages(connections=con):
            for tf in reader.deserialize(raw, c.msgtype).transforms:
                if tf.header.frame_id != map_frame or tf.child_frame_id != child:
                    continue
                s = tf.header.stamp
                q, tr = tf.transform.rotation, tf.transform.translation
                poses[s.sec * 1_000_000_000 + s.nanosec] = (
                    quat_wxyz_to_matrix((q.w, q.x, q.y, q.z)), np.array([tr.x, tr.y, tr.z]))
    return poses


class Trajectory:
    """Base poses from poses.npz, interpolated exactly as replay_poses_l2.py does."""

    def __init__(self, path: Path):
        d = np.load(path)
        self.t0 = float(d["t"][0])
        self.t = d["t"] - self.t0
        self.pos = d["pos"].astype(np.float64)
        q = d["quat_wxyz"].astype(np.float64)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.quat = q

    def at(self, t: float):
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        a = float(np.clip((t - self.t[i - 1]) / max(self.t[i] - self.t[i - 1], 1e-9), 0.0, 1.0))
        q = (1 - a) * self.quat[i - 1] + a * self.quat[i]
        return quat_wxyz_to_matrix(q), (1 - a) * self.pos[i - 1] + a * self.pos[i]


def pixel_rays(grid: RayGrid) -> np.ndarray:
    """Unit ray of every grid pixel, (H, W, 3), in the grid's (z-flipped) frame."""
    el = np.radians(grid.elevations())[:, None]
    az = np.radians(180.0 - np.arange(grid.width) * grid.azimuth_step)[None, :]
    return np.stack(np.broadcast_arrays(np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                                        np.sin(el) + 0 * az), axis=-1)


def save_figure(path: Path, panels, titles):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = panels[1][panels[1] > 0]
    clip = max(float(np.percentile(ref, 99)) if ref.size else 1.0, 1.0)
    fig, axes = plt.subplots(len(panels), 1, figsize=(16, 1.4 * len(panels)), constrained_layout=True)
    for ax, img, title in zip(axes, panels, titles):
        ax.imshow(np.ma.masked_where(img <= 0, np.minimum(img, clip)), cmap="turbo", vmin=0, vmax=clip,
                  aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fill_dead_columns(depth: np.ndarray, max_fill: float = 0.1, labels: np.ndarray | None = None):
    """Fill the grid sensor's skipped columns from their neighbours.

    Float rounding in the tick azimuths makes the Dense_Grid sensor land two
    ticks in one column and skip the next, so a few fixed columns (170, 443,
    648, 921 at 1024 wide) are empty in every scan. A column counts as dead when
    at most `max_fill` of its pixels have a return. Each pixel takes the mean of
    its left and right neighbours when they agree (within 5% + 5 cm), else the
    nearer one (the projection's nearest-wins rule). It stays empty when either
    neighbour is empty.

    With `labels` (per-pixel class image aligned with depth), a filled pixel takes
    the nearer neighbour's label and (depth, labels) is returned.
    """
    out = depth.copy()
    lab = None if labels is None else labels.copy()
    dead = np.where((depth > 0).mean(0) <= max_fill)[0]
    for c in dead:
        cl, cr = (c - 1) % depth.shape[1], (c + 1) % depth.shape[1]
        left, right = depth[:, cl], depth[:, cr]
        both = (left > 0) & (right > 0)
        agree = np.abs(left - right) <= 0.05 * np.minimum(left, right) + 0.05
        out[:, c] = np.where(both, np.where(agree, 0.5 * (left + right), np.minimum(left, right)), depth[:, c])
        if lab is not None:
            lab[:, c] = np.where(both, np.where(left <= right, labels[:, cl], labels[:, cr]), labels[:, c])
    return out if lab is None else (out, lab)


def coarse_grid(grid: RayGrid, fh: int, fw: int) -> RayGrid:
    """The grid with every fh-th row and fw-th column. Its rays are exactly the fine grid's
    rows 0, fh, 2fh, ... and columns 0, fw, ... (same band, step x fh / x fw), so a
    decimated dense target is what a dense sensor on the coarse grid would measure."""
    if (fh, fw) == (1, 1):
        return grid
    assert grid.height % fh == 0 and grid.width % fw == 0, (grid, fh, fw)
    return RayGrid(grid.height // fh, grid.width // fw, grid.h_up, grid.h_down)


def _grid_episode(job):
    """Pairs for one episode (worker process). Returns (frames, totals, figures written)."""
    ep, ep_idx, split, args, grid, dmin, dmax = job
    l2, gr = np.load(ep / "l2_scans.npz"), np.load(ep / "grid_scans.npz")
    lt, gt = l2["t"], gr["t"]
    # Each L2 scan's grid scan: the one closest in time (same rotor turn).
    match = np.clip(np.searchsorted(gt, lt), 1, len(gt) - 1)
    match = np.where(np.abs(gt[match - 1] - lt) < np.abs(gt[match] - lt), match - 1, match)
    frames, figs = [], 0
    tot = {"target_fill": 0.0, "input_fill": 0.0, "dt": 0.0, "n": 0}
    for k, end in enumerate(list(range(args.window, len(lt) + 1, args.stride))[: args.limit]):
        start = end - args.window
        js = match[start:end]
        dt = float(np.abs(gt[js] - lt[start:end]).max())
        if dt > args.max_dt:
            continue
        xin = l2["points"][l2["offsets"][start]:l2["offsets"][end]].astype(np.float64) * FLIP
        xt = np.concatenate([gr["points"][gr["offsets"][j]:gr["offsets"][j + 1]] for j in js]).astype(np.float64) * FLIP
        fh, fw = args.decimate
        inp = coarse_grid(grid, fh, fw).project(xin, np.zeros(len(xin)), dmin, dmax)[..., lidar_grid.CH_DEPTH]
        tgt = fill_dead_columns(grid.project(xt, np.zeros(len(xt)), dmin, dmax)[..., lidar_grid.CH_DEPTH])
        tgt = tgt[::fh, ::fw]
        sid = ep_idx * 100_000 + k  # unique across episodes and workers
        name = f"{sid:07d}_s0.npz"
        np.savez(args.out / name, depth_sim=tgt[None].astype(np.float32),
                 depth_pr=inp[None].astype(np.float32), valid_sim=np.ones((1, *tgt.shape), dtype=bool))
        frames.append({"file_name": name, "sim_sample_id": sid, "seed": 0, "episode": ep.name,
                       "t_ref": float(np.median(lt[start:end])), "dt": dt, "split": split})
        tot["target_fill"] += float((tgt > 0).mean())
        tot["input_fill"] += float((inp > 0).mean())
        tot["dt"] += dt
        tot["n"] += 1
        if figs < max(1, args.figures // 10) and k % 211 == 0:
            save_figure(args.out / "figures" / f"{split}_{sid:07d}.png", [inp, tgt],
                        [f"input: L2 sim  fill={(inp > 0).mean():.3f}",
                         f"target: dense grid, same pose and time  fill={(tgt > 0).mean():.3f}"])
            figs += 1
    print(f"{ep.name}: {len(frames)} pairs ({split})", flush=True)
    return frames, tot


def _label_episode(job):
    """Semantic labels for the existing pairs of one episode (worker process).

    Rebuilds each pair's target window exactly as _grid_episode does, projecting the
    per-point classes of grid_labels.npz (tools/label_grid_scans.py) through the same
    nearest-wins projection, and checks the rebuilt depth against the stored depth_sim.
    """
    ep, frames, args, grid, dmin, dmax = job
    l2, gr, gl = np.load(ep / "l2_scans.npz"), np.load(ep / "grid_scans.npz"), np.load(ep / "grid_labels.npz")
    lt, gt, cls = l2["t"], gr["t"], gl["cls"]
    match = np.clip(np.searchsorted(gt, lt), 1, len(gt) - 1)
    match = np.where(np.abs(gt[match - 1] - lt) < np.abs(gt[match] - lt), match - 1, match)
    ends = list(range(args.window, len(lt) + 1, args.stride))
    out = args.labels_for / "labels"
    hist = np.zeros(256, np.int64)
    checked, mismatch = 0, 0.0
    for n, f in enumerate(frames):
        end = ends[f["sim_sample_id"] % 100_000]
        js = match[end - args.window:end]
        sl = [slice(gr["offsets"][j], gr["offsets"][j + 1]) for j in js]
        xt = np.concatenate([gr["points"][s] for s in sl]).astype(np.float64) * FLIP
        lab = np.concatenate([cls[s] for s in sl]).astype(np.float64)
        img = grid.project(xt, lab, dmin, dmax)
        tgt, labels = fill_dead_columns(img[..., lidar_grid.CH_DEPTH],
                                        labels=np.rint(img[..., lidar_grid.CH_REFLECTANCE]).astype(np.uint8))
        fh, fw = args.decimate
        tgt, labels = tgt[::fh, ::fw], np.ascontiguousarray(labels[::fh, ::fw])
        labels[tgt <= 0] = 0
        np.save(out / (Path(f["file_name"]).stem + ".npy"), labels)
        hist += np.bincount(labels.ravel(), minlength=256)
        if n % 25 == 0:  # the rebuilt target must be the stored one
            stored = np.load(args.labels_for / f["file_name"])["depth_sim"][0]
            mismatch += float((np.abs(stored - tgt) > 1e-3).mean())
            checked += 1
    print(f"{ep.name}: {len(frames)} label images; depth mismatch vs stored "
          f"{mismatch / max(checked, 1):.2e} (over {checked} checked)", flush=True)
    return hist, mismatch, checked


def label_pairs(args, grid: RayGrid, dmin: float, dmax: float) -> None:
    from concurrent.futures import ProcessPoolExecutor

    frames = json.loads((args.labels_for / "frames.json").read_text())
    (args.labels_for / "labels").mkdir(exist_ok=True)
    by_ep = {}
    for f in frames:
        by_ep.setdefault(f["episode"], []).append(f)
    jobs = [(args.replay_dir / ep, fs, args, grid, dmin, dmax) for ep, fs in sorted(by_ep.items())]
    hist, mismatch, checked = np.zeros(256, np.int64), 0.0, 0
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for h, m, c in pool.map(_label_episode, jobs):
            hist, mismatch, checked = hist + h, mismatch + m, checked + c
    from semantic_classes import RAW_CLASSES as CLASSES

    share = hist[: len(CLASSES)] / hist.sum()
    stats = {"pairs": len(frames), "depth_mismatch": mismatch / max(checked, 1), "checked": checked,
             "pixel_share": {CLASSES[i]: round(float(share[i]), 4) for i in range(len(CLASSES))}}
    (args.labels_for / "labels" / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def grid_pairs(args, grid: RayGrid, dmin: float, dmax: float) -> None:
    """Pairs from replay_poses_l2.py --target-grid output (l2_scans.npz + grid_scans.npz),
    one worker process per episode."""
    from concurrent.futures import ProcessPoolExecutor

    episodes = sorted(e for e in args.replay_dir.iterdir()
                      if (e / "l2_scans.npz").exists() and (e / "grid_scans.npz").exists())
    if args.episodes is not None:
        episodes = [e for e in episodes if e.name in args.episodes]
    test_eps = {e.name for e in episodes[len(episodes) - args.test_episodes:]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)
    jobs = [(ep, i, "test" if ep.name in test_eps else "train", args, grid, dmin, dmax)
            for i, ep in enumerate(episodes)]
    frames = []
    tot = {"target_fill": 0.0, "input_fill": 0.0, "dt": 0.0, "n": 0}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for ep_frames, ep_tot in pool.map(_grid_episode, jobs):
            frames += ep_frames
            for key in tot:
                tot[key] += ep_tot[key]
    (args.out / "frames.json").write_text(json.dumps(frames, indent=1))
    n = max(tot.pop("n"), 1)
    stats = {k: v / n for k, v in tot.items()}
    stats.update(num_pairs=len(frames), num_train=sum(f["split"] == "train" for f in frames),
                 target="grid", window=args.window, stride=args.stride, test_episodes=sorted(test_eps),
                 decimate=list(args.decimate), resolution=[grid.height // args.decimate[0],
                                                           grid.width // args.decimate[1]])
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--l2-dataset", type=Path, default=Path("r2flow/data/go2w_l2_sim/dataset"))
    p.add_argument("--rotary-dataset", type=Path, default=Path("r2flow/data/go2w_nav_sim/dataset"))
    p.add_argument("--replay-dir", type=Path, default=Path("r2flow/data/rosbags/simulated_l2_replay"))
    p.add_argument("--bags-dir", type=Path, default=Path("r2flow/data/rosbags/simulated_bags"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", choices=("rotary", "grid"), default="rotary",
                   help="rotary: the old go2w_nav_sim scans, re-projected; grid: dense grid rendered with the L2")
    p.add_argument("--window", type=int, default=2, help="--target grid: L2 scans per sweep")
    p.add_argument("--stride", type=int, default=1, help="--target grid: window stride (scans)")
    p.add_argument("--test-episodes", type=int, default=2, help="--target grid: last N episodes held out")
    p.add_argument("--decimate", type=int, nargs=2, default=(1, 1), metavar=("FH", "FW"),
                   help="--target grid: coarser grid, every FH-th row / FW-th column. The L2 input is "
                        "projected onto the coarse grid; the dense target and labels are decimated")
    p.add_argument("--workers", type=int, default=10, help="--target grid: episodes processed in parallel")
    p.add_argument("--windows", type=int, default=3, help="L2 sweeps paired with each rotary scan")
    p.add_argument("--max-dt", type=float, default=0.6, help="max |t_L2 - t_rotary| (s)")
    p.add_argument("--rotary-band", type=float, nargs=2, default=(-24.0, 11.0),
                   help="elevation band (deg) the rotary sensor covers in its own frame")
    p.add_argument("--unknown", choices=("input", "keep-empty"), default="input",
                   help="target value where the rotary sensor never looked")
    p.add_argument("--episodes", nargs="*", default=None, help="restrict to these episodes")
    p.add_argument("--limit", type=int, default=None, help="rotary scans per episode (smoke)")
    p.add_argument("--figures", type=int, default=16)
    p.add_argument("--labels-for", type=Path, default=None,
                   help="--target grid: write <dir>/labels/<stem>.npy (uint8 classes, tools/semantic_classes.py) "
                        "for the existing pairs in <dir>, from <replay ep>/grid_labels.npz")
    args = p.parse_args(argv)

    info = json.loads((args.l2_dataset / "sensor_info.json").read_text())
    grid = lidar_grid.grid_from_sensor_info(info)
    dmin, dmax = info["min_depth"], info["max_depth"]
    if args.target == "grid":
        if args.max_dt == 0.6:
            args.max_dt = 0.1  # same rotor turn: within a few sim frames
        if args.labels_for is not None:
            label_pairs(args, grid, dmin, dmax)
            return
        grid_pairs(args, grid, dmin, dmax)
        return
    rays = pixel_rays(grid).reshape(-1, 3) * FLIP  # unflipped L2 sensor frame
    r_mount = l2_mount_rotation()

    l2_frames = json.loads((args.l2_dataset / "frames.json").read_text())
    rot_frames = json.loads((args.rotary_dataset / "frames.json").read_text())
    l2_by_ep: dict[str, list] = {}
    for f in l2_frames:
        l2_by_ep.setdefault(f["episode"], []).append(f)
    episodes = sorted(l2_by_ep) if args.episodes is None else args.episodes

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(exist_ok=True)
    frames, num_figs = [], 0
    tot = {"target_fill": 0.0, "input_fill": 0.0, "valid_frac": 0.0, "dt": 0.0, "n": 0}
    for ep in episodes:
        l2 = sorted(l2_by_ep[ep], key=lambda f: f["t_ref"])
        l2_t = np.array([f["t_ref"] for f in l2])
        traj = Trajectory(args.replay_dir / ep / "poses.npz")
        mount_xyz = np.load(args.replay_dir / ep / "l2_scans.npz")["mount"].astype(np.float64)
        scan_pose = read_scan_poses(args.bags_dir / ep / "bag")
        rots = [f for f in rot_frames if f["episode"] == ep][: args.limit]
        n0 = len(frames)
        for rf in rots:
            key = int(round(rf["stamp"] * 1e9))
            match = min(scan_pose, key=lambda k: abs(k - key)) if scan_pose else None
            if match is None or abs(match - key) > 2e6:
                continue
            r_s, t_s = scan_pose[match]
            xyz_rot, _ = lidar_grid.load_scan(args.rotary_dataset / "velodyne_points" / "data" / rf["file_name"])
            xyz_map = xyz_rot.astype(np.float64) @ r_s.T + t_s
            t_rel = rf["stamp"] - traj.t0
            near = np.argsort(np.abs(l2_t - t_rel))[: args.windows]
            for k, j in enumerate(sorted(near, key=lambda j: l2_t[j])):
                dt = float(l2_t[j] - t_rel)
                if abs(dt) > args.max_dt:
                    continue
                r_b, t_b = traj.at(float(l2_t[j]))
                r_l2, t_l2 = r_b @ r_mount, t_b + r_b @ mount_xyz
                xyz_l2 = (xyz_map - t_l2) @ r_l2  # == R_l2^T (p - t)
                tgt = grid.project(xyz_l2 * FLIP, np.zeros(len(xyz_l2)), dmin, dmax)[..., lidar_grid.CH_DEPTH]
                xyz_in, _ = lidar_grid.load_scan(args.l2_dataset / "velodyne_points" / "data" / l2[j]["file_name"])
                inp = grid.project(xyz_in.astype(np.float64), np.zeros(len(xyz_in)), dmin, dmax)[
                    ..., lidar_grid.CH_DEPTH]
                # Which target pixels the rotary sensor could have seen.
                d_rot = rays @ (r_l2.T @ r_s).T  # ray in rotary frame (rows: r_s^T r_l2 d)
                el = np.degrees(np.arcsin(np.clip(d_rot[:, 2], -1, 1))).reshape(grid.height, grid.width)
                valid = (el >= args.rotary_band[0]) & (el <= args.rotary_band[1])
                if args.unknown == "input":
                    tgt = np.where(valid, tgt, inp)
                name = f"{rf['sample_id']:06d}_s{k}.npz"
                np.savez_compressed(args.out / name, depth_sim=tgt[None].astype(np.float32),
                                    depth_pr=inp[None].astype(np.float32), valid_sim=valid[None])
                frames.append({"file_name": name, "sim_sample_id": rf["sample_id"], "seed": k,
                               "l2_sample_id": l2[j]["sample_id"], "dt": dt, "episode": ep,
                               "split": rf["split"]})
                tot["target_fill"] += float((tgt > 0).mean())
                tot["input_fill"] += float((inp > 0).mean())
                tot["valid_frac"] += float(valid.mean())
                tot["dt"] += abs(dt)
                tot["n"] += 1
                if num_figs < args.figures and k == 0 and len(frames) % 37 == 1:
                    save_figure(args.out / "figures" / f"{rf['split']}_{rf['sample_id']:06d}.png",
                                [inp, tgt, np.where(valid, 0, 1.0) * dmax],
                                [f"input: L2 sim  fill={(inp > 0).mean():.3f}",
                                 f"target: rotary sim in L2 frame  fill={(tgt > 0).mean():.3f}  dt={dt:+.2f}s",
                                 f"outside rotary band (unknown)  {1 - valid.mean():.3f}"])
                    num_figs += 1
        print(f"{ep}: {len(frames) - n0} pairs from {len(rots)} rotary scans", flush=True)

    (args.out / "frames.json").write_text(json.dumps(frames, indent=1))
    n = max(tot.pop("n"), 1)
    stats = {k: v / n for k, v in tot.items()}
    stats.update(num_pairs=len(frames), num_train=sum(f["split"] == "train" for f in frames),
                 unknown=args.unknown, windows=args.windows)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
