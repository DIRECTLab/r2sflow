"""Frame-to-frame tools for real->sim sequences.

Range images live on the common grid (64 x 1024, elevation 0..-24 deg, see
artifacts.ray_directions), in the "grid frame": the L2 sensor frame with z negated.
Consecutive frames are related by a rigid transform. In sim it comes from the
replayed sensor poses (tools/make_temporal_index.py); on the real bag, which has
no /tf, from ICP between consecutive input sweeps (icp below).

Used by the temporal-consistency study:
  * warp_depth: re-render frame a's depth as seen from frame b (z-buffered), for
    warm-starting, the previous-output condition channel, the temporal loss and the
    flicker metrics;
  * to_norm / to_metric: differentiable versions of LiDARUtility's logscale
    convert/restore (those run under no_grad);
  * temporal_metrics: how much an output sequence changes beyond the true motion;
  * support_filter / ema_fuse: the "filter" and "ema" inference options
    (tools/eval_temporal.py, tools/real2sim_node.py).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from r2flow.utils.artifacts import H_DOWN, H_UP, ray_directions

GRID_FLIP = np.diag([1.0, 1.0, -1.0, 1.0])


def grid_transform(pose_a: np.ndarray, pose_b: np.ndarray) -> np.ndarray:
    """4x4 taking grid-frame points of frame a to grid-frame points of frame b.

    pose_*: sensor -> world (4, 4), in the sensor frame (the grid frame with z negated).
    """
    return GRID_FLIP @ np.linalg.inv(pose_b) @ pose_a @ GRID_FLIP


def warp_depth(depth: torch.Tensor, T: torch.Tensor, min_depth: float = 0.5,
               max_depth: float = 30.0) -> torch.Tensor:
    """Re-render range images (B, 1, H, W) of frame a from frame b.

    T: (B, 4, 4) or (4, 4), grid frame a -> grid frame b. Each return is moved
    rigidly and splatted to its nearest pixel; the nearest return wins (z-buffer).
    0 means no return. Differentiable in the depth values (not the pixel choice).
    """
    B, _, H, W = depth.shape
    if T.dim() == 2:
        T = T.expand(B, 4, 4)
    T = T.to(depth)
    p = (depth * ray_directions(H, W, device=depth.device)[None]).flatten(2)  # B,3,N
    q = T[:, :3, :3] @ p + T[:, :3, 3:]
    r = q.norm(dim=1)
    el = torch.rad2deg(torch.asin((q[:, 2] / r.clamp_min(1e-6)).clamp(-1, 1)))
    az = torch.rad2deg(torch.atan2(q[:, 1], q[:, 0]))
    row = torch.round((H_UP - el) / ((H_UP - H_DOWN) / H)).long()
    col = torch.remainder(torch.round((180.0 - az) / (360.0 / W)).long(), W)
    ok = (depth.flatten(1) > 0) & (row >= 0) & (row < H) & (r > min_depth) & (r < max_depth)
    idx = torch.arange(B, device=depth.device)[:, None] * H * W + row.clamp(0, H - 1) * W + col
    out = torch.full((B * H * W,), float("inf"), device=depth.device, dtype=r.dtype)
    out = out.scatter_reduce(0, idx[ok], r[ok], reduce="amin", include_self=True)
    out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
    return out.view(B, 1, H, W)


def fill_holes(depth: torch.Tensor, iters: int = 2, min_neighbours: int = 3) -> torch.Tensor:
    """Close the pinholes a forward warp leaves (surfaces seen closer than before).

    An empty pixel with at least `min_neighbours` returns in its 3x3 window takes
    the nearest of them (foreground wins, like the z-buffer). Larger holes, which
    are true disocclusions or new field of view, stay empty.
    """
    for _ in range(iters):
        empty = depth <= 0
        pad = F.pad(F.pad(depth, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
        big = torch.where(pad > 0, pad, torch.full_like(pad, float("inf")))
        nearest = -F.max_pool2d(-big, 3, 1)
        count = F.avg_pool2d((pad > 0).float(), 3, 1) * 9
        depth = torch.where(empty & (count >= min_neighbours) & torch.isfinite(nearest), nearest, depth)
    return depth


def support_filter(d: torch.Tensor, w: torch.Tensor, rel: float = 0.05, abs_m: float = 0.10) -> torch.Tensor:
    """Keep returns of d (1,1,H,W) with a return of w within rel*d + abs_m in their 3x3
    window, or with no return of w in that window at all (nothing to check against).

    w is the previous raw output warped into this frame: a return the model draws in
    one frame but not where the last frame saw the same place is dropped as flicker.
    """
    pad = F.pad(F.pad(w, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
    nb = F.unfold(pad, 3).view(1, 9, *d.shape[-2:])
    has = nb > 0
    diff = torch.where(has, (nb - d).abs(), torch.full_like(nb, float("inf"))).min(1, keepdim=True).values
    keep = (d > 0) & ((diff < rel * d + abs_m) | ~has.any(1, keepdim=True))
    return d * keep


def ema_fuse(d: torch.Tensor, w: torch.Tensor, rel: float = 0.05, abs_m: float = 0.10) -> torch.Tensor:
    """Average returns of d with the previous fused output warped into this frame (w)
    where both have a return within rel*d + abs_m of each other; elsewhere keep d."""
    agree = (d > 0) & (w > 0) & ((d - w).abs() < rel * d + abs_m)
    return torch.where(agree, 0.5 * (d + w), d)


def to_norm(depth: torch.Tensor, min_depth: float = 0.5, max_depth: float = 30.0) -> torch.Tensor:
    """Metric depth -> logscale [-1, 1] (no return = -1). Differentiable."""
    mask = ((depth > min_depth) & (depth < max_depth)).to(depth)
    n = torch.log2(depth.clamp_min(0) + 1) / np.log2(max_depth + 1)
    return (2 * n * mask - 1).clamp(-1, 1)


def to_metric(x: torch.Tensor, min_depth: float = 0.5, max_depth: float = 30.0) -> torch.Tensor:
    """Logscale [-1, 1] -> metric depth (0 = no return). Differentiable."""
    d = torch.exp2(((x + 1) / 2).clamp(0, 1) * np.log2(max_depth + 1)) - 1
    return d * ((d > min_depth) & (d < max_depth)).to(d)


def icp(src: np.ndarray, dst: np.ndarray, init: np.ndarray | None = None, iters: int = 40,
        max_dist: float = 0.5, min_dist: float = 0.1) -> np.ndarray:
    """Point-to-point ICP: the 4x4 T with T @ src ~= dst. Correspondence radius anneals."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    T = np.eye(4) if init is None else init.copy()
    radius = max_dist
    for _ in range(iters):
        p = src @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(p, distance_upper_bound=radius)
        m = np.isfinite(d)
        if m.sum() < 50:
            break
        a, b = p[m], dst[j[m]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        T = step @ T
        radius = max(min_dist, radius * 0.85)
        if np.linalg.norm(step[:3, 3]) < 1e-5 and np.abs(R - np.eye(3)).max() < 1e-6:
            break
    return T


def points(depth: torch.Tensor) -> torch.Tensor:
    """(1, H, W) or (1, 1, H, W) depth -> (N, 3) points of its returns, grid frame."""
    d = depth.reshape(1, 1, *depth.shape[-2:])
    xyz = (d * ray_directions(*d.shape[-2:], device=d.device)[None])[0].flatten(1).T
    return xyz[d.flatten() > 0]


def temporal_metrics(prev: torch.Tensor, cur: torch.Tensor, T: torch.Tensor,
                     max_points: int = 16384, support_m: float = 0.10, gen=None) -> dict:
    """How much `cur` differs from `prev` moved by the true motion T (prev grid -> cur grid).

    t_abs_rel   mean |cur - warp(prev)| / warp(prev) on pixels both have
    t_flip      share of pixels whose occupancy differs, among pixels either has
    t_chamfer_m symmetric mean nearest-neighbour distance between the point sets (m)
    t_unsupported  share of points with no counterpart within `support_m`, both ways
    Static geometry seen twice gives ~0; field-of-view changes and disocclusions do
    not, so compare against the same metrics on the ground-truth sequence.
    """
    w = fill_holes(warp_depth(prev, T))  # pinholes are splatting, not change
    a, b = w[0, 0], cur.reshape(w.shape)[0, 0]
    both, either = (a > 0) & (b > 0), (a > 0) | (b > 0)
    out = {
        "t_abs_rel": ((b - a).abs() / a.clamp_min(1e-6))[both].mean().item() if both.any() else float("nan"),
        "t_flip": ((a > 0) ^ (b > 0))[either].float().mean().item() if either.any() else float("nan"),
    }
    pa = points(prev)
    pa = pa @ T[:3, :3].T.to(pa) + T[:3, 3].to(pa)
    pb = points(cur)
    if len(pa) == 0 or len(pb) == 0:
        return out | {"t_chamfer_m": float("nan"), "t_unsupported": float("nan")}

    def sub(p):
        if len(p) <= max_points:
            return p
        return p[torch.randperm(len(p), generator=gen)[:max_points].to(p.device)]

    pa, pb = sub(pa), sub(pb)
    d = torch.cdist(pa, pb)
    da, db = d.min(1).values, d.min(0).values
    out["t_chamfer_m"] = 0.5 * (da.mean() + db.mean()).item()
    out["t_unsupported"] = 0.5 * ((da > support_m).float().mean() + (db > support_m).float().mean()).item()
    return out
