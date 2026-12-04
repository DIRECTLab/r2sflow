#!/usr/bin/env python3
"""ROS 2 bag of saved real-bag output sequences (tools/eval_temporal.py --save-real), for RViz.

Topics (sensor_msgs/PointCloud2, frame --frame-id, stamped with each window's t_ref):
    /real2sim/input          the real L2 window, projected onto the common grid
                             (with --self-mask: after removing the robot's own body;
                             /real2sim/input_raw then carries the unfiltered window)
    /real2sim/<name>         one topic per --outputs name=path.npz
    --camera-topic           with --camera-bag: copied unchanged from the original
                             recording for the same time span (default the Go2 camera)

Points are published in the sensor's own frame (grid frame with z negated), as
tools/real2sim_node.py does, so this bag overlays on the node's own bags.

    python tools/temporal_bag.py --out-bag logs/temporal/<run>/rviz_bridge \\
        --outputs cloud=<eval>/bridge_s4_real_ema.npz cloud_fresh=<eval>/bridge_s4_real_fresh.npz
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
from r2flow.utils.artifacts import to_xyz  # noqa: E402
from real2sim_node import make_cloud  # noqa: E402

ZFLIP = np.array([1.0, 1.0, -1.0])


def points(depth: np.ndarray) -> np.ndarray:
    """(1, H, W) or (H, W) grid-frame depth -> (N, 3) points in the sensor frame."""
    d = torch.from_numpy(np.asarray(depth, dtype=np.float32).reshape(1, 1, *depth.shape[-2:]))
    xyz = to_xyz(d)[0].flatten(1).T.numpy()
    return xyz[d.flatten().numpy() > 0] * ZFLIP


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-bag", type=Path, required=True)
    p.add_argument("--outputs", nargs="+", required=True, help="name=path.npz (eval_temporal --save-real)")
    p.add_argument("--real", default="go2_common_real")
    p.add_argument("--frame-id", default="go2/utlidar_lidar")
    p.add_argument("--camera-bag", type=Path, default=None,
                   help="original recording to copy camera messages from (e.g. r2flow/data/rosbags/go2_mocam_loop)")
    p.add_argument("--camera-topic", default="/go2/camera/image_raw")
    p.add_argument("--self-mask", type=Path, default=None, help="tools/make_self_mask.py output")
    args = p.parse_args(argv)

    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    outputs = {}
    for spec in args.outputs:
        name, path = spec.split("=", 1)
        outputs[name] = np.load(path)["depth"]
    n = min(len(v) for v in outputs.values())
    # Same frames, same order as eval_temporal.real_sequence.
    root = Path("r2flow/data") / args.real / "dataset"
    frames = sorted((f for f in json.loads((root / "frames.json").read_text()) if f["split"] == "test"),
                    key=lambda f: f["t_ref"])[:n]
    grid = lidar_grid.RayGrid(64, 1024, 0.0, -24.0)
    if args.out_bag.exists():
        raise SystemExit(f"{args.out_bag} exists; pick a new --out-bag")
    store = get_typestore(Stores.ROS2_HUMBLE)
    with Writer(args.out_bag, version=8) as writer:
        conns = {"input": writer.add_connection("/real2sim/input", "sensor_msgs/msg/PointCloud2", typestore=store)}
        self_mask = lidar_grid.load_self_mask(args.self_mask) if args.self_mask else None
        if self_mask is not None:
            conns["input_raw"] = writer.add_connection("/real2sim/input_raw", "sensor_msgs/msg/PointCloud2",
                                                       typestore=store)
        for name in outputs:
            conns[name] = writer.add_connection(f"/real2sim/{name}", "sensor_msgs/msg/PointCloud2", typestore=store)
        for k, f in enumerate(frames):
            xyz, _ = lidar_grid.load_scan(root / "velodyne_points" / "data" / f["file_name"])
            r = np.linalg.norm(xyz, axis=1)
            xyz = xyz[(r > 0.5) & (r < 30.0)]
            clouds = {}
            if self_mask is not None:
                clouds["input_raw"] = points(grid.project(xyz, np.zeros(len(xyz)), 0.5, 30.0)[..., lidar_grid.CH_DEPTH])
                xyz = lidar_grid.apply_self_mask(grid, xyz, *self_mask)
            clouds["input"] = points(grid.project(xyz, np.zeros(len(xyz)), 0.5, 30.0)[..., lidar_grid.CH_DEPTH])
            clouds |= {name: points(v[k].astype(np.float32)) for name, v in outputs.items()}
            ns = int(f["t_ref"] * 1e9)
            for name, pts in clouds.items():
                msg = make_cloud(store.types, pts, args.frame_id, ns)
                writer.write(conns[name], ns, store.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2"))
        num_images = 0
        if args.camera_bag is not None:
            from rosbags.highlevel import AnyReader

            # Each window's t_ref is its middle, so start half a window early.
            start = int((frames[0]["t_ref"] - frames[0].get("window_seconds", 0.5) / 2) * 1e9)
            stop = int((frames[-1]["t_ref"] + frames[-1].get("window_seconds", 0.5) / 2) * 1e9)
            with AnyReader([args.camera_bag], default_typestore=store) as reader:
                src = [c for c in reader.connections if c.topic == args.camera_topic]
                if not src:
                    raise SystemExit(f"{args.camera_topic} not in {args.camera_bag}")
                cam = writer.add_connection(args.camera_topic, src[0].msgtype, typestore=store)
                for _, t, raw in reader.messages(connections=src, start=start, stop=stop):
                    writer.write(cam, t, raw)  # same CDR bytes, original receive time
                    num_images += 1
    print(f"wrote {n} frames x {len(conns)} cloud topics + {num_images} camera images to {args.out_bag} "
          f"({frames[-1]['t_ref'] - frames[0]['t_ref']:.1f} s)")


if __name__ == "__main__":
    main()
