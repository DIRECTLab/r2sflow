#!/usr/bin/env python3
"""Run the conditional real->sim model on a live (or replayed) Go2 utlidar stream.

Pipeline per output scan, the same as training data preparation
(tools/rosbag2_go2_to_r2flow.py): accumulate `--messages-per-scan` utlidar
messages in a sliding window, flip z (the utlidar frame is z-down), project onto
the shared -24..0 deg grid, translate with the model, then unproject and flip z
back so the output cloud is in the input's frame.

With odometry (`--odom-topic`, default /go2/odom) each output is also checked
against the previous one, moved by the robot's motion (`--temporal`, as in
tools/eval_temporal.py): "filter" drops returns the previous raw output does not
support, "ema" also averages returns that agree with the previous fused output.
The lidar is not in the TF tree, so its pose on the body is a fixed extrinsic:
the URDF `radar` link rotated by `--lidar-yaw` about its own z (from
tools/calib_lidar_yaw.py). Without a pose for a sweep, the history is reset and
that sweep is published unfiltered.

Two front ends share `Real2SimRunner`:

  ROS 2 node (needs rclpy *and* torch in one environment):
      python tools/real2sim_node.py ros --ckpt <cond .pth> --steps 1 --bf16
      subscribes /go2/raw_lidar and /go2/odom, publishes /real2sim/cloud and /real2sim/input

  Semantic labels (optional, RangeNet from tools/train_seg.py): `--seg-ckpt` segments
  the translated sweep (/real2sim/semantic), `--sparse-seg-ckpt` the raw input
  (/real2sim/semantic_sparse), so the two can be compared on the same scans. Both
  are x,y,z,rgb,label clouds coloured by tools/semantic_classes.COLORS.

  Person detection (RangeNet from tools/train_seg.py --task human), the same way:
  `--person-ckpt` on the translated sweep (/real2sim/person), `--sparse-person-ckpt`
  on the raw input (/real2sim/person_sparse); points are grey (background) or red
  (person). Without --ckpt only the input-side segmenters run, on the `--grid`
  projection, and /real2sim/cloud is not published:
      python tools/real2sim_node.py ros --sparse-person-ckpt logs/people/clean/seg_direct/model.pth

  Grids: a student trained on a coarser grid (spherical-64x512, -32x1024, -32x512)
  runs on that grid; every segmenter must have been trained on the same grid.

  Offline replay (no ROS install; rosbags + torch): reads a bag, runs the model
  on every sweep, writes a rosbag2 with the input and output clouds for RViz,
  and reports latency.
      python tools/real2sim_node.py bag --ckpt <cond .pth> --steps 1 --bf16 \
          --bag r2flow/data/rosbags/go2_mocam_loop --out-bag logs/real2sim_replay
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import r2flow.utils.flow as flow  # noqa: E402
from lidar_grid import CH_DEPTH, RayGrid, apply_self_mask, load_self_mask  # noqa: E402
from r2flow.utils import temporal  # noqa: E402
from r2flow.utils.inference import setup_model  # noqa: E402

# Ray grid per training dataset; must match r2flow.utils.lidar.SPHERICAL_RAY_ANGLES.
GRIDS = {
    "go2w_pseudoreal": RayGrid(64, 1024, h_up=0.0, h_down=-24.0),
    "go2w_common_sim": RayGrid(64, 1024, h_up=0.0, h_down=-24.0),
    "go2w_l2_sim": RayGrid(64, 1024, h_up=0.0, h_down=-24.0),
}
# Depth range of the input-only path (no real->sim model), as tools/make_seg_inputs.py.
SEG_MIN_DEPTH, SEG_MAX_DEPTH = 0.5, 30.0


def grid_for(dataset: str, resolution) -> RayGrid:
    """The dataset's ray grid at `resolution` (H, W): the resolution study's coarser
    grids keep the elevation span and decimate rows/columns (make_render_pairs --decimate)."""
    g = GRIDS[dataset]
    return RayGrid(int(resolution[0]), int(resolution[1]), h_up=g.h_up, h_down=g.h_down)

# base_link -> utlidar: the URDF radar_joint (xyz, rpy) and the yaw about the sensor's
# own z that tools/calib_lidar_yaw.py measured from the floor (1.1 deg median error
# on rosbag2_2026_12_02-13_17_20; the URDF orientation alone is 24 deg off).
RADAR_XYZ = (0.28945, 0.0, -0.046825)
RADAR_RPY = (0.0, 2.8782, 0.0)
LIDAR_YAW_DEG = 242.0


def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def lidar_extrinsic(xyz=RADAR_XYZ, rpy=RADAR_RPY, yaw_deg=LIDAR_YAW_DEG) -> np.ndarray:
    """4x4 base_link <- utlidar (points in the lidar frame to points in base_link)."""
    T = np.eye(4)
    T[:3, :3] = rot_rpy(*rpy) @ rot_rpy(0.0, 0.0, np.radians(yaw_deg))
    T[:3, 3] = xyz
    return T


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PoseBuffer:
    """Recent odometry (time, position, quaternion xyzw), interpolated at any time inside it.

    /go2/odom comes over WebRTC in bursts, stamped on arrival: median 13 ms apart, but
    gaps of 0.25-0.5 s are common (165 in the 85 s of rosbag2_2026_12_02-13_17_20).
    max_gap 0.6 s bridges them; at 0.25 s two thirds of the sweeps went unfiltered.
    """

    def __init__(self, seconds: float = 5.0, max_gap: float = 0.6):
        self.items = collections.deque()
        self.seconds, self.max_gap = seconds, max_gap

    def add(self, t: float, pos, quat):
        self.items.append((t, np.asarray(pos, float), np.asarray(quat, float)))
        while self.items and self.items[0][0] < t - self.seconds:
            self.items.popleft()

    def at(self, t: float) -> np.ndarray | None:
        """4x4 base -> odom at time t, or None if t is not bracketed closely enough."""
        if not self.items:
            return None
        ts = np.array([i[0] for i in self.items])
        k = int(np.searchsorted(ts, t))
        if k == 0 or k == len(ts):  # outside: allow a short extrapolation-free hold
            j = 0 if k == 0 else len(ts) - 1
            if abs(ts[j] - t) > self.max_gap:
                return None
            a = b = self.items[j]
            f = 0.0
        else:
            a, b = self.items[k - 1], self.items[k]
            if b[0] - a[0] > self.max_gap:
                return None
            f = (t - a[0]) / max(b[0] - a[0], 1e-9)
        qb = b[2] if np.dot(a[2], b[2]) >= 0 else -b[2]  # nlerp: fine over one odom period
        T = np.eye(4)
        T[:3, :3] = quat_matrix((1 - f) * a[2] + f * qb)
        T[:3, 3] = (1 - f) * a[1] + f * b[1]
        return T


def import_rangenet():
    """r2flow.metrics.models.rangenet without its package __init__ files.

    Those import every metric backbone (torchsparse, ...), which the robot env does
    not install; rangenet.py itself needs only torch/torchvision. Registering it under
    its full name lets tools/eval_seg.py and tools/train_seg.py import it as usual."""
    import importlib.util
    import types

    name = "r2flow.metrics.models.rangenet"
    if name in sys.modules:
        return sys.modules[name]
    try:
        from r2flow.metrics.models import rangenet
        return rangenet
    except ImportError:
        pass
    for pkg in ("r2flow.metrics", "r2flow.metrics.models"):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = mod
    spec = importlib.util.spec_from_file_location(name, ROOT / "r2flow/metrics/models/rangenet.py")
    rangenet = importlib.util.module_from_spec(spec)
    sys.modules[name] = rangenet
    spec.loader.exec_module(rangenet)
    sys.modules["r2flow.metrics.models"].rangenet = rangenet
    return rangenet


class Segmenter:
    """A RangeNet from tools/train_seg.py on (1, 1, H, W) metric depth -> (H, W) class ids.

    bf16 autocast and channels-last: about 52 ms a sweep for RangeNet21 on the Orin
    Nano with the rest of the stack running, against 75 ms channels-first and 87 ms
    in fp16. The network (not the input normalisation, whose torchvision Normalize
    copies its mean from the CPU) is replayed as a CUDA graph."""

    def __init__(self, ckpt: Path, device: torch.device, cuda_graph: bool = True, on: str = "output",
                 task: str | None = None):
        import_rangenet()
        from eval_seg import load_model
        from semantic_classes import TASKS
        from train_seg import make_input

        self.path, self.on = Path(ckpt), on  # on: "output" (translated sweep) or "input" (raw scan)
        self.model, self.pre, self.train_args = load_model(self.path, device)
        self.task = self.train_args["task"]
        assert task is None or self.task == task, f"{ckpt} is a {self.task!r} segmenter, expected {task!r}"
        self.model = self.model.to(memory_format=torch.channels_last)
        self.make_input, self.classes = make_input, TASKS[self.task]["classes"]
        # rgb packed as RViz reads it: 0x00RRGGBB in a float32 field
        c = TASKS[self.task]["colors"].astype(np.uint32)
        self.rgb = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
        self.cuda_graph = cuda_graph and device.type == "cuda"
        self.graph = None

    def net(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            return self.model(x).argmax(1)

    @torch.no_grad()
    def __call__(self, depth: torch.Tensor) -> torch.Tensor:
        x = self.make_input(depth, self.pre).contiguous(memory_format=torch.channels_last)
        if not self.cuda_graph:
            return self.net(x)[0]
        if self.graph is None:
            self.static_in = x.clone()
            side = torch.cuda.Stream(x.device)
            side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.net(self.static_in)
            torch.cuda.current_stream(x.device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_out = self.net(self.static_in)
        self.static_in.copy_(x)
        self.graph.replay()
        return self.static_out[0].clone()


Sweep = collections.namedtuple("Sweep", "in_xyz out_xyz seconds labels seg_seconds")


class Real2SimRunner:
    def __init__(self, ckpt, steps=4, device="cuda", bf16=True,
                 messages_per_scan=8, stride=2, flip_z=True, seed=0, self_mask=None,
                 noise="fixed", cuda_graph=True, temporal_mode="ema", extrinsic=None,
                 max_jump_m=1.0, seg_ckpt=None, sparse_seg_ckpt=None,
                 person_ckpt=None, sparse_person_ckpt=None, grid=(64, 1024)):
        self.device = torch.device(device)
        # tools/make_self_mask.py: drop the robot's own body before projection. The
        # mask is per pixel of the grid it was made on (64 x 1024), and is applied on
        # that grid to the points, so it works whatever grid the model runs on.
        self.self_mask = load_self_mask(self_mask) if self_mask else None
        if self.self_mask is not None:
            self.mask_grid = grid_for("go2w_pseudoreal", self.self_mask[0].shape)
        self.model = self.cfg = None
        if ckpt is not None:
            self.model, self.lidar_utils, self.cfg = setup_model(ckpt, device=self.device)
            assert self.model.cond_channels == 1, "expected a conditional model"
            self.grid = grid_for(self.cfg.data.dataset, self.cfg.data.resolution)
            self.min_depth, self.max_depth = self.cfg.data.min_depth, self.cfg.data.max_depth
        else:
            assert seg_ckpt is None and person_ckpt is None, "segmenting the output needs --ckpt"
            self.grid = grid_for("go2w_pseudoreal", grid)
            self.min_depth, self.max_depth = SEG_MIN_DEPTH, SEG_MAX_DEPTH
        from r2flow.utils.artifacts import ray_directions
        self.rays = ray_directions(self.grid.height, self.grid.width, device=self.device)
        self.steps, self.bf16, self.flip_z = steps, bf16, flip_z
        self.window = collections.deque(maxlen=messages_per_scan)
        self.times = collections.deque(maxlen=messages_per_scan)
        self.stride = stride
        self.since_emit = 0
        self.emitted = 0
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.zsign = np.array([1.0, 1.0, -1.0 if flip_z else 1.0])
        # "fixed" reuses one noise draw for every sweep, which flickers less than a
        # fresh draw (tools/eval_temporal.py).
        assert noise in ("fixed", "fresh"), noise
        self.noise_mode = noise
        self.fixed_noise = torch.randn((1, 1, self.grid.height, self.grid.width),
                                       generator=self.generator, device=self.device)
        # On a Jetson the CPU, not the GPU, sets the pace at batch 1: launching the
        # kernels of one step takes longer than running them. A CUDA graph replays
        # the whole Euler integration as one launch (about 2x faster per step on the
        # Orin Nano for the b64 student). Captured on the first sweep.
        self.cuda_graph = cuda_graph and self.device.type == "cuda"
        self.graph = None
        # Temporal filtering against the previous sweep, moved by odometry.
        assert temporal_mode in ("none", "filter", "ema"), temporal_mode
        self.temporal_mode = temporal_mode
        self.extrinsic = lidar_extrinsic() if extrinsic is None else extrinsic
        self.max_jump_m = max_jump_m
        self.depth_kw = dict(min_depth=self.min_depth, max_depth=self.max_depth)
        self.prev_out = self.prev_raw = self.prev_pose = None
        self.stats = collections.Counter()
        # Segmenters (tools/train_seg.py), each optional, keyed by their topic name:
        #   "semantic"/"person"                on the translated, stabilised sweep
        #                                      (trained on real->sim outputs)
        #   "semantic_sparse"/"person_sparse"  on the raw self-masked input
        #                                      (trained on the sparse L2 scan)
        self.segmenters = {}
        for key, path, on, task in (("semantic", seg_ckpt, "output", "nav"),
                                    ("semantic_sparse", sparse_seg_ckpt, "input", "nav"),
                                    ("person", person_ckpt, "output", "human"),
                                    ("person_sparse", sparse_person_ckpt, "input", "human")):
            if path:
                self.segmenters[key] = Segmenter(path, self.device, self.cuda_graph, on, task)

    def integrate(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Euler from t=0 to 1 in `steps` steps, the same as flow.euler_trajectory."""
        dt = 1.0 / self.steps
        for i in range(self.steps):
            t = torch.full((x.shape[0],), i * dt, device=x.device, dtype=x.dtype)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                v = self.model(t, x, cond=cond).float()
            x = x + dt * v
        return x

    def capture(self, x: torch.Tensor, cond: torch.Tensor):
        """Record integrate() into a CUDA graph with static input and output buffers."""
        self.static_x, self.static_cond = x.clone(), cond.clone()
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):  # warm-up outside the graph (cuDNN autotuning etc.)
            for _ in range(2):
                self.integrate(self.static_x, self.static_cond)
        torch.cuda.current_stream(self.device).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = self.integrate(self.static_x, self.static_cond)

    def push(self, xyz: np.ndarray, stamp: float = 0.0, poses: PoseBuffer | None = None):
        """Add one message received at `stamp` (s). Returns (input_xyz, output_xyz, seconds)
        when a sweep is due. `poses`: odometry, looked up at the window's middle time."""
        self.window.append(xyz)
        self.times.append(stamp)
        self.since_emit += 1
        if len(self.window) < self.window.maxlen or (self.emitted and self.since_emit < self.stride):
            return None
        self.since_emit = 0
        self.emitted += 1
        pose = None
        if poses is not None:
            base = poses.at(0.5 * (self.times[0] + self.times[-1]))
            pose = None if base is None else base @ self.extrinsic  # lidar -> odom
        return self.process(np.concatenate(self.window), pose)

    def depth_image(self, xyz: np.ndarray) -> torch.Tensor:
        xyz = xyz * self.zsign
        if self.self_mask is not None:
            xyz = apply_self_mask(self.mask_grid, xyz, *self.self_mask)
        image = self.grid.project(xyz, np.zeros(len(xyz)), self.min_depth, self.max_depth)
        return torch.from_numpy(image[..., CH_DEPTH])[None, None].to(self.device)

    def to_points(self, depth: torch.Tensor) -> np.ndarray:
        if self.model is not None:
            xyz = self.lidar_utils.convert_metric_depth(depth, format="cartesian")[0]
        else:
            xyz = depth[0] * self.rays
        keep = (depth[0, 0] > 0).flatten()
        pts = xyz.flatten(1).T[keep].cpu().numpy().astype(np.float64)
        return pts * self.zsign  # back to the sensor's own frame

    @staticmethod
    def point_labels(labels: torch.Tensor, depth: torch.Tensor) -> np.ndarray:
        """Per-pixel class ids -> one per point of to_points(depth), in the same order."""
        keep = (depth[0, 0] > 0).flatten()
        return labels.flatten()[keep].to(torch.uint8).cpu().numpy()

    @torch.no_grad()
    def translate(self, depth: torch.Tensor) -> torch.Tensor:
        lu, cfg = self.lidar_utils, self.cfg
        cond = flow.encode(lu, depth, None, cfg.data.data_format, False)
        if self.noise_mode == "fixed":
            noise = self.fixed_noise
        else:
            noise = torch.randn(cond.shape, generator=self.generator, device=self.device)
        x = cond + cfg.flow.bridge_sigma * noise if cfg.flow.source == "bridge" else noise

        if self.cuda_graph:
            if self.graph is None:
                self.capture(x, cond)
            self.static_x.copy_(x)
            self.static_cond.copy_(cond)
            self.graph.replay()
            x = self.static_out.clone()
        else:
            x = self.integrate(x, cond)
        return flow.decode(lu, x, cfg.data.data_format, False)[0]

    @torch.no_grad()
    def stabilise(self, raw: torch.Tensor, pose: np.ndarray | None) -> torch.Tensor:
        """Filter / fuse `raw` against the previous sweep moved into this one by odometry."""
        if self.temporal_mode == "none":
            return raw
        T = None
        if pose is not None and self.prev_pose is not None:
            Tg = temporal.grid_transform(self.prev_pose, pose)
            if np.linalg.norm(Tg[:3, 3]) < self.max_jump_m:
                T = torch.from_numpy(Tg).float().to(self.device)
            else:
                self.stats["jump_resets"] += 1
        if T is None:
            self.stats["unfiltered"] += 1
            out = raw
        else:
            out = temporal.support_filter(raw, temporal.warp_depth(self.prev_raw, T, **self.depth_kw))
            self.stats["returns_raw"] += int((raw > 0).sum())
            self.stats["returns_kept"] += int((out > 0).sum())
            if self.temporal_mode == "ema":
                out = temporal.ema_fuse(out, temporal.warp_depth(self.prev_out, T, **self.depth_kw))
            self.stats["filtered"] += 1
        self.prev_out, self.prev_raw = out, raw
        self.prev_pose = pose  # None resets: the next sweep has nothing to compare with
        return out

    def process(self, xyz: np.ndarray, pose: np.ndarray | None = None):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        depth = self.depth_image(xyz)
        out = out_xyz = None
        if self.model is not None:
            out = self.stabilise(self.translate(depth), pose)
            out_xyz = self.to_points(out)
        labels, t_seg = {}, time.perf_counter()
        for key, seg in self.segmenters.items():
            source = out if seg.on == "output" else depth
            labels[key] = self.point_labels(seg(source), source)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        return Sweep(self.to_points(depth), out_xyz, t_end - t, labels, t_end - t_seg)


def make_runner(args) -> Real2SimRunner:
    return Real2SimRunner(args.ckpt, args.steps, args.device, args.bf16,
                          args.messages_per_scan, args.stride, not args.no_flip_z,
                          self_mask=args.self_mask, noise=args.noise,
                          cuda_graph=not args.no_cuda_graph, temporal_mode=args.temporal,
                          extrinsic=lidar_extrinsic(yaw_deg=args.lidar_yaw),
                          seg_ckpt=args.seg_ckpt, sparse_seg_ckpt=args.sparse_seg_ckpt,
                          person_ckpt=args.person_ckpt, sparse_person_ckpt=args.sparse_person_ckpt,
                          grid=args.grid)


# ------------------------------------------------------------------ PointCloud2
XYZ = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
# x y z, rgb (0x00RRGGBB in a float32, as RViz reads it), class id, padding to 20 bytes
XYZ_RGB_LABEL = np.dtype({"names": ["x", "y", "z", "rgb", "label"],
                          "formats": ["<f4", "<f4", "<f4", "<f4", "u1"],
                          "offsets": [0, 4, 8, 12, 16], "itemsize": 20})
_FIELD_TYPE = {"<f4": 7, "|u1": 2}  # sensor_msgs/PointField FLOAT32, UINT8


def point_fields(PointField, dtype: np.dtype):
    return [PointField(name=n, offset=dtype.fields[n][1], datatype=_FIELD_TYPE[dtype.fields[n][0].str], count=1)
            for n in dtype.names]


def pack_points(xyz: np.ndarray, labels: np.ndarray | None = None, rgb: np.ndarray | None = None) -> np.ndarray:
    """Structured array for a PointCloud2: x,y,z, plus rgb and label when labels are given."""
    data = np.zeros(len(xyz), XYZ if labels is None else XYZ_RGB_LABEL)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if labels is not None:
        data["label"], data["rgb"] = labels, rgb[labels]
    return data


def make_cloud(types, data: np.ndarray, frame_id: str, stamp_ns: int):
    """sensor_msgs/PointCloud2 from pack_points() output, for a rosbags typestore."""
    Header, Time = types["std_msgs/msg/Header"], types["builtin_interfaces/msg/Time"]
    PointCloud2, PointField = types["sensor_msgs/msg/PointCloud2"], types["sensor_msgs/msg/PointField"]
    step = data.dtype.itemsize
    return PointCloud2(
        header=Header(stamp=Time(sec=stamp_ns // 10**9, nanosec=stamp_ns % 10**9), frame_id=frame_id),
        height=1, width=len(data), fields=point_fields(PointField, data.dtype), is_bigendian=False,
        point_step=step, row_step=step * len(data), data=data.view(np.uint8).reshape(-1),
        is_dense=True,
    )


def seg_clouds(runner: Real2SimRunner, sweep: Sweep) -> dict:
    """topic -> packed labelled points, for every segmenter that ran on this sweep."""
    out = {}
    for key, labels in sweep.labels.items():
        xyz = sweep.out_xyz if runner.segmenters[key].on == "output" else sweep.in_xyz
        out[f"/real2sim/{key}"] = pack_points(xyz, labels, runner.segmenters[key].rgb)
    return out


def class_shares(runner: Real2SimRunner, sweep: Sweep) -> str:
    parts = []
    for key, labels in sweep.labels.items():
        classes = runner.segmenters[key].classes
        share = np.bincount(labels, minlength=len(classes)) / max(len(labels), 1)
        top = sorted(((s, c) for c, s in zip(classes, share) if s >= 0.05 and c != "person"), reverse=True)
        text = " ".join(f"{c} {s:.0%}" for s, c in top)
        if "person" in classes:  # rare, so always shown, as a point count
            text = f"person {int(np.sum(labels == classes.index('person')))} pts"
        parts.append(f"{key}: {text}")
    return "; ".join(parts)


def run_bag(args):
    import bag_io
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    runner = make_runner(args)
    store = get_typestore(Stores.ROS2_HUMBLE)
    frame_id = args.frame_id
    latencies, fills = [], []
    out_bag = Path(args.out_bag)
    if out_bag.exists():
        raise SystemExit(f"{out_bag} exists; pick a new --out-bag")
    out_bag.parent.mkdir(parents=True, exist_ok=True)
    poses = None
    with bag_io.open_reader([Path(args.bag)]) as reader, Writer(out_bag, version=8) as writer:
        topics = {c.topic for c in reader.connections}
        if args.topic not in topics:
            raise SystemExit(f"topic {args.topic!r} not in bag. available: {sorted(topics)}")
        if args.odom_topic in topics and args.temporal != "none":
            poses = PoseBuffer()
        elif args.temporal != "none":
            print(f"no {args.odom_topic} in the bag: sweeps are published unfiltered")
        conns = [c for c in reader.connections if c.topic in (args.topic, args.odom_topic)]
        out_topics = ["/real2sim/input"] + (["/real2sim/cloud"] if runner.model is not None else []) \
            + [f"/real2sim/{k}" for k in runner.segmenters]
        out_conns = {t: writer.add_connection(t, "sensor_msgs/msg/PointCloud2", typestore=store) for t in out_topics}
        seg_times, shares = [], {k: [] for k in runner.segmenters}
        i = -1
        # Receive (log) times for both streams, as the live node sees them.
        for conn, logt, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.topic == args.odom_topic:
                if poses is not None:
                    p, o = msg.pose.pose.position, msg.pose.pose.orientation
                    poses.add(logt * 1e-9, (p.x, p.y, p.z), (o.x, o.y, o.z, o.w))
                continue
            i += 1
            if args.start_message is not None and i < args.start_message:
                continue
            xyz, _ = bag_io.as_xyzi(bag_io.decode_pointcloud(msg))
            sweep = runner.push(xyz, logt * 1e-9, poses)
            if sweep is None:
                continue
            if runner.emitted > args.warmup:
                latencies.append(sweep.seconds)
                seg_times.append(sweep.seg_seconds)
            fills.append((len(sweep.in_xyz), 0 if sweep.out_xyz is None else len(sweep.out_xyz)))
            for key, labels in sweep.labels.items():
                shares[key].append(np.bincount(labels, minlength=len(runner.segmenters[key].classes)))
            ns = int(bag_io.stamp_seconds(msg.header) * 1e9)
            clouds = {"/real2sim/input": pack_points(sweep.in_xyz), **seg_clouds(runner, sweep)}
            if sweep.out_xyz is not None:
                clouds["/real2sim/cloud"] = pack_points(sweep.out_xyz)
            for topic, data in clouds.items():
                cloud = make_cloud(store.types, data, frame_id, ns)
                writer.write(out_conns[topic], ns, store.serialize_cdr(cloud, "sensor_msgs/msg/PointCloud2"))
            if args.limit and runner.emitted >= args.limit:
                break
    lat = np.array(latencies) if latencies else np.zeros(1)
    s = runner.stats
    report = {
        "ckpt": str(args.ckpt), "steps": args.steps, "bf16": args.bf16,
        "noise": args.noise, "cuda_graph": runner.cuda_graph,
        "temporal": args.temporal, "lidar_yaw": args.lidar_yaw,
        "sweeps": runner.emitted,
        "latency_ms": {"mean": 1e3 * lat.mean(), "p50": 1e3 * np.percentile(lat, 50),
                       "p95": 1e3 * np.percentile(lat, 95), "max": 1e3 * lat.max()},
        "points_in_mean": float(np.mean([f[0] for f in fills])),
        "points_out_mean": float(np.mean([f[1] for f in fills])),
        # share of raw returns the warped previous sweep supports; a wrong extrinsic
        # or bad odometry shows up here first
        "temporal_stats": {**s, "support_kept": s["returns_kept"] / max(s["returns_raw"], 1)},
        "grid": [runner.grid.height, runner.grid.width],
        "seg_ckpts": {k: str(seg.path) for k, seg in runner.segmenters.items()},
        "seg_latency_ms": ({"p50": 1e3 * np.percentile(seg_times, 50), "p95": 1e3 * np.percentile(seg_times, 95)}
                           if seg_times and runner.segmenters else None),
        # share of all labelled points per class, over the whole replay
        "class_share": {k: dict(zip(runner.segmenters[k].classes,
                                    np.round(np.sum(v, 0) / max(np.sum(v), 1), 4).tolist()))
                        for k, v in shares.items() if v},
        "sweep_period_ms": 1e3 * args.stride * 0.065,  # utlidar message ~65 ms
        "out_bag": str(out_bag),
    }
    (out_bag.parent / f"{out_bag.name}_latency.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def run_ros(args):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header

    from bag_io import as_xyzi, decode_pointcloud

    runner = make_runner(args)
    poses = PoseBuffer() if args.temporal != "none" else None

    def to_msg(data, header):
        step = data.dtype.itemsize
        return PointCloud2(
            header=Header(stamp=header.stamp, frame_id=header.frame_id), height=1,
            width=len(data), fields=point_fields(PointField, data.dtype), is_bigendian=False,
            point_step=step, row_step=step * len(data), data=data.tobytes(), is_dense=True,
        )

    class Real2SimNode(Node):
        def __init__(self):
            super().__init__("real2sim")
            topics = ["/real2sim/input"] + (["/real2sim/cloud"] if runner.model is not None else []) \
                + [f"/real2sim/{k}" for k in runner.segmenters]
            self.pubs = {t: self.create_publisher(PointCloud2, t, 2) for t in topics}
            self.create_subscription(PointCloud2, args.topic, self.callback, qos_profile_sensor_data)
            if poses is not None:
                self.create_subscription(Odometry, args.odom_topic, self.on_odom, 20)

        def now(self) -> float:
            # Receive time on this machine for both streams: the lidar header stamp is
            # the robot's own clock, which odometry does not share.
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, msg):
            p, o = msg.pose.pose.position, msg.pose.pose.orientation
            poses.add(self.now(), (p.x, p.y, p.z), (o.x, o.y, o.z, o.w))

        def callback(self, msg):
            xyz, _ = as_xyzi(decode_pointcloud(msg))
            sweep = runner.push(xyz, self.now(), poses)
            if sweep is None:
                return
            clouds = {"/real2sim/input": pack_points(sweep.in_xyz), **seg_clouds(runner, sweep)}
            if sweep.out_xyz is not None:
                clouds["/real2sim/cloud"] = pack_points(sweep.out_xyz)
            for topic, data in clouds.items():
                self.pubs[topic].publish(to_msg(data, msg.header))
            s = runner.stats
            seg = (f"; seg {1e3 * sweep.seg_seconds:.0f} ms ({class_shares(runner, sweep)})"
                   if sweep.labels else "")
            self.get_logger().info(
                f"real2sim {len(sweep.in_xyz)} -> {0 if sweep.out_xyz is None else len(sweep.out_xyz)} pts in {1e3 * sweep.seconds:.1f} ms; "
                f"filtered {s['filtered']}, unfiltered {s['unfiltered']}, "
                f"support {s['returns_kept'] / max(s['returns_raw'], 1):.2f}{seg}",
                throttle_duration_sec=2.0)

    rclpy.init()
    rclpy.spin(Real2SimNode())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("ros", "bag"))
    p.add_argument("--ckpt", type=Path, default=None,
                   help="real->sim model; optional when only input-side segmenters run")
    p.add_argument("--grid", type=lambda s: tuple(int(v) for v in s.split("x")), default=(64, 1024),
                   help="HxW projection grid without --ckpt (with --ckpt the model's own grid)")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--topic", default="/go2/raw_lidar")
    p.add_argument("--odom-topic", default="/go2/odom")
    p.add_argument("--messages-per-scan", type=int, default=8)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--no-flip-z", action="store_true")
    p.add_argument("--self-mask", type=Path, default=None,
                   help="tools/make_self_mask.py output: remove the robot's own body from the input")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--noise", choices=("fixed", "fresh"), default="fixed",
                   help="fixed: one noise draw for every sweep (steadier); fresh: a new draw per sweep")
    p.add_argument("--no-cuda-graph", action="store_true",
                   help="run the model eagerly instead of replaying a captured CUDA graph")
    p.add_argument("--temporal", choices=("none", "filter", "ema"), default="ema",
                   help="check each sweep against the previous one moved by odometry")
    p.add_argument("--lidar-yaw", type=float, default=LIDAR_YAW_DEG,
                   help="utlidar yaw about its own z relative to the URDF radar link (deg)")
    p.add_argument("--seg-ckpt", type=Path, default=None,
                   help="tools/train_seg.py model trained on real->sim outputs: segments the "
                        "translated sweep, published as /real2sim/semantic")
    p.add_argument("--sparse-seg-ckpt", type=Path, default=None,
                   help="tools/train_seg.py model trained on sparse scans: segments the raw input, "
                        "published as /real2sim/semantic_sparse")
    p.add_argument("--person-ckpt", type=Path, default=None,
                   help="tools/train_seg.py --task human model trained on real->sim outputs: "
                        "segments the translated sweep, published as /real2sim/person")
    p.add_argument("--sparse-person-ckpt", type=Path, default=None,
                   help="tools/train_seg.py --task human model trained on the L2 scan: segments "
                        "the raw input, published as /real2sim/person_sparse")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bag", type=Path, help="bag mode: input rosbag2")
    p.add_argument("--out-bag", type=Path, help="bag mode: output rosbag2 directory")
    p.add_argument("--frame-id", default="go2/utlidar_lidar")
    p.add_argument("--start-message", type=int, default=None,
                   help="bag mode: skip to this message (e.g. the held-out tail)")
    p.add_argument("--limit", type=int, default=0, help="bag mode: stop after N sweeps")
    p.add_argument("--warmup", type=int, default=3, help="sweeps excluded from latency")
    args = p.parse_args(argv)
    run_bag(args) if args.mode == "bag" else run_ros(args)


if __name__ == "__main__":
    main()
