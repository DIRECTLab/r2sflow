#!/usr/bin/env python3
"""Calibrate the utlidar's yaw on the Go2 body from the floor (for tools/real2sim_node.py).

The lidar is not in the TF tree. Its orientation is taken as the URDF `radar` link
(base_link -> radar, rpy 0 2.8782 0) rotated by psi about the sensor's own z. The
lidar sits ~15 deg off vertical, so world-up seen from the sensor pins psi down:
in each 8-message window, RANSAC-fit the floor plane; its normal (pointing at the
sensor) is world-up in the sensor frame. The same vector predicted from the
odometry attitude and the extrinsic must agree. Grid-search psi, report the error.

ICP between windows does not work for this: overlapping windows share most points,
and even disjoint ones recover only a fraction of the odometry motion.

    python tools/calib_lidar_yaw.py --bag ~/rosbag2_2026_12_02-13_17_20
    # rosbag2_2026_12_02-13_17_20: psi 240.5 deg (--every 1: 242.0), median error ~1.2 deg;
    # the URDF orientation alone is 24 deg off

Needs a bag with /go2/raw_lidar and /go2/odom, with the robot standing on a floor.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bag_io  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--bag", type=Path, required=True)
p.add_argument("--lidar-topic", default="/go2/raw_lidar")
p.add_argument("--odom-topic", default="/go2/odom")
p.add_argument("--every", type=int, default=4, help="use every n-th window (RANSAC is slow on a Jetson)")
args = p.parse_args()
bag = args.bag
MSGS, STRIDE = 8, 2
R_base_radar = Rot.from_euler("xyz", [0, 2.8782, 0]).as_matrix()
t_base_radar = np.array([0.28945, 0, -0.046825])

lidar, odom = [], []
with bag_io.open_reader([bag], "ros2_humble") as reader:
    conns = [c for c in reader.connections if c.topic in (args.lidar_topic, args.odom_topic)]
    for conn, logt, raw in reader.messages(connections=conns):
        msg = reader.deserialize(raw, conn.msgtype)
        if conn.topic == args.odom_topic:
            p, o = msg.pose.pose.position, msg.pose.pose.orientation
            odom.append((logt * 1e-9, [p.x, p.y, p.z], [o.x, o.y, o.z, o.w]))
        else:
            lidar.append((logt * 1e-9, bag_io.as_xyzi(bag_io.decode_pointcloud(msg))[0]))
ot = np.array([o[0] for o in odom])
opos = np.array([o[1] for o in odom])
slerp = Slerp(ot, Rot.from_quat([o[2] for o in odom]))
rng = np.random.default_rng(0)


def floor_up(pts):
    """RANSAC plane near the sensor; returns (unit normal pointing at the sensor, height) or None."""
    r = np.linalg.norm(pts, axis=1)
    p = pts[(r > 0.5) & (r < 3.0)]
    if len(p) < 300:
        return None
    best, best_n = None, 0
    for _ in range(300):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        if d < 0:
            n, d = -n, -d  # sensor (origin) on the positive side: n points at the sensor
        if not 0.15 < d < 0.6 or abs(n[2]) < 0.8:  # floor: 15-60 cm away, roughly along +-z
            continue
        inl = np.abs(p @ n + d) < 0.03
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    if best is None or best_n < 200:
        return None
    q = p[best]
    c = q.mean(0)
    n = np.linalg.svd(q - c)[2][-1]
    if -n @ c < 0:
        n = -n
    return n, -n @ c, best_n


meas, att, heights = [], [], []
for end in range(MSGS - 1, len(lidar), STRIDE * args.every):
    pts = np.concatenate([x for _, x in lidar[end - MSGS + 1:end + 1]])
    f = floor_up(pts)
    if f is None:
        continue
    tmid = 0.5 * (lidar[end - MSGS + 1][0] + lidar[end][0])
    R_wb = slerp([np.clip(tmid, ot[0], ot[-1])]).as_matrix()[0]
    meas.append(f[0])
    att.append(R_wb.T @ np.array([0, 0, 1.0]))  # world up in base frame
    heights.append(f[1])
meas, att = np.array(meas), np.array(att)
print(f"{len(meas)} windows with a floor fit; floor distance median {np.median(heights):.3f} m")
print(f"measured up (sensor frame), median: {np.median(meas, axis=0).round(3)}; "
      f"tilt {np.degrees(np.arccos(np.clip(np.abs(np.median(meas, axis=0))[2], 0, 1))):.1f} deg, "
      f"azimuth {np.degrees(np.arctan2(*np.median(meas, axis=0)[[1, 0]])):.1f} deg")
print(f"base pitch/roll from odom: up-in-base median {np.median(att, axis=0).round(3)}")


def err(psi, R_extra=np.eye(3)):
    Rx = R_base_radar @ Rot.from_euler("z", psi, degrees=True).as_matrix() @ R_extra
    pred = att @ Rx  # (Rx^T a) for each row
    return np.degrees(np.arccos(np.clip((pred * meas).sum(1), -1, 1)))


grid = [(psi, np.median(err(psi))) for psi in np.arange(0, 360, 0.5)]
psi, e = min(grid, key=lambda g: g[1])
print(f"best psi {psi:.1f} deg: median angle error {e:.2f} deg (p90 {np.percentile(err(psi), 90):.2f})")
print("  psi=0 (URDF as is): median %.2f deg" % np.median(err(0)))
print(f"pass --lidar-yaw {psi:.1f} to tools/real2sim_node.py (default {242.0})")
