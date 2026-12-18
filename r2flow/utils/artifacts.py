"""Synthetic real-sensor artifacts for sim range images, and statistics to calibrate them.

Applies to range images on the common real/sim grid (64x1024, elevation 0..-24 deg,
z-flipped Unitree L2 frame; see docs/REAL2SIM.md). Everything works on metric depth
(B, 1, H, W) with 0 = no return, so it runs both on CPU (calibration,
tools/artifact_stats.py) and inside the training loop on GPU.

`inject` corrupts a clean L2-sim input the way the real sensor does, and labels every
pixel it touched:

    NOISE      range noise, sigma = noise_abs + noise_rel * d, plus a heavy tail
               (noise_tail_prob of returns get + noise_tail_sigma)  (label only if |dd| > 5 cm)
    DROPPED    raydrop, p = drop_base + drop_range * d / max_depth (return removed)
    FLOATER    a return placed in mid-air on a random ray, short of whatever is there
    MIXED      a pixel next to a depth jump moved to a depth between the two surfaces
    MULTIPATH  a return pushed further along its ray (behind the true surface)

`artifact_stats` measures what the real sensor's artifacts change. It uses the floor,
which is a known plane in this frame and makes up ~half of all returns: range noise
is the spread of floor heights, and multipath shows up as points below the floor. It
also measures 3D isolation (floaters) and fill. Comparing the stats of real scans,
clean L2-sim scans and injected L2-sim scans is how `ArtifactConfig` was tuned.
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F

# Pixel labels written by `inject`.
CLEAN, NOISE, DROPPED, FLOATER, MIXED, MULTIPATH = range(6)
LABEL_NAMES = {NOISE: "noise", DROPPED: "dropped", FLOATER: "floater", MIXED: "mixed", MULTIPATH: "multipath"}

# Common grid (r2flow/utils/lidar.py get_go2w_common_linear_ray_angles, tools/lidar_grid.RayGrid).
H_UP, H_DOWN = 0.0, -24.0
# Floor plane in the z-flipped L2 frame: n . p = FLOOR_OFFSET (n points at the floor), the
# calibrated mount of ../lidargen sensors/unitree_l2.py; checked on real and sim sweeps.
FLOOR_NORMAL = (-0.129, 0.193, -0.973)
FLOOR_OFFSET = 0.332


@dataclasses.dataclass
class ArtifactConfig:
    noise_abs: float = 0.01
    noise_rel: float = 0.005
    noise_tail_prob: float = 0.0  # share of returns with heavy-tailed noise
    noise_tail_sigma: float = 0.1
    drop_base: float = 0.0
    drop_range: float = 0.0
    floater_rate: float = 0.0     # floaters per existing return
    floater_max_range: float = 3.0
    mixed_prob: float = 0.0       # per pixel next to a depth jump
    mixed_jump: float = 0.5       # m, what counts as a jump
    multipath_prob: float = 0.0   # per return
    multipath_scale: tuple[float, float] = (1.1, 1.6)
    min_depth: float = 0.5
    max_depth: float = 30.0


# Presets, calibrated against go2_common_real where the data allows:
#   l2_noise   range noise only: fitted (tools/artifact_stats.py --noise-only --match
#              floor_sigma_m floor_tail_frac nn_rel_p90) so injected L2-sim floors match real
#              (sigma 2.25 vs 2.48 cm, >6 cm tail 16% vs 18%). The real L2 shows no excess
#              of floaters, multipath or raydrop over the L2 sim on these grids, so only
#              noise is calibrated.
#   l2_ghosts  l2_noise + floaters, mixed pixels, multipath and raydrop at hand-set rates,
#              to train their removal explicitly (not calibrated: see above).
#   l2_harsh   a shifted sensor for domain-gap tests, never used in training: twice the
#              noise, a heavier tail, and 2-3x the raydrop, floaters, mixed pixels and
#              multipath of l2_ghosts.
PRESETS = {
    "none": ArtifactConfig(noise_abs=0.0, noise_rel=0.0),
    "l2_noise": ArtifactConfig(noise_abs=0.0077, noise_rel=0.0081, noise_tail_prob=0.176,
                               noise_tail_sigma=0.193),
    "l2_ghosts": ArtifactConfig(noise_abs=0.0077, noise_rel=0.0081, noise_tail_prob=0.176,
                                noise_tail_sigma=0.193, drop_base=0.05, drop_range=0.2,
                                floater_rate=0.02, floater_max_range=3.0, mixed_prob=0.3,
                                multipath_prob=0.01, multipath_scale=(1.1, 1.6)),
    "l2_harsh": ArtifactConfig(noise_abs=0.0154, noise_rel=0.0162, noise_tail_prob=0.3,
                               noise_tail_sigma=0.3, drop_base=0.15, drop_range=0.4,
                               floater_rate=0.05, floater_max_range=4.0, mixed_prob=0.6,
                               multipath_prob=0.03, multipath_scale=(1.1, 1.8)),
}


def get_config(name_or_json: str | None) -> ArtifactConfig | None:
    """A preset name, a JSON object of ArtifactConfig fields, or None/'' for off."""
    if not name_or_json:
        return None
    if name_or_json in PRESETS:
        return dataclasses.replace(PRESETS[name_or_json])
    import json

    fields = json.loads(name_or_json)
    if "multipath_scale" in fields:
        fields["multipath_scale"] = tuple(fields["multipath_scale"])
    return ArtifactConfig(**fields)


def ray_directions(height: int, width: int, device=None) -> torch.Tensor:
    """Unit ray of every pixel, (3, H, W), matching tools/lidar_grid.RayGrid."""
    step_el = (H_UP - H_DOWN) / height
    el = torch.deg2rad(H_UP - torch.arange(height, device=device, dtype=torch.float32) * step_el)
    az = torch.deg2rad(180.0 - torch.arange(width, device=device, dtype=torch.float32) * 360.0 / width)
    el, az = torch.meshgrid(el, az, indexing="ij")
    return torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()])


def to_xyz(depth: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) metric depth -> (B, 3, H, W) points (0 where there is no return)."""
    return depth * ray_directions(*depth.shape[-2:], device=depth.device)[None]


def floor_height(xyz: torch.Tensor) -> torch.Tensor:
    """Height above the calibrated floor plane, (B, 1, H, W)."""
    n = torch.tensor(FLOOR_NORMAL, device=xyz.device, dtype=xyz.dtype).view(1, 3, 1, 1)
    return FLOOR_OFFSET - (xyz * n).sum(1, keepdim=True)


def nearest_neighbour(xyz: torch.Tensor, valid: torch.Tensor, kh: int = 5, kw: int = 9) -> torch.Tensor:
    """3D distance from every return to the nearest other return in a kh x kw pixel window."""
    B, _, H, W = xyz.shape
    pad = (kw // 2, kw // 2, kh // 2, kh // 2)
    # Circular in azimuth, zero (invalid) above/below the band.
    xp = F.pad(F.pad(xyz, (pad[0], pad[1], 0, 0), mode="circular"), (0, 0, pad[2], pad[3]))
    vp = F.pad(F.pad(valid.float(), (pad[0], pad[1], 0, 0), mode="circular"), (0, 0, pad[2], pad[3]))
    nb = F.unfold(xp, (kh, kw)).view(B, 3, kh * kw, H * W)
    nv = F.unfold(vp, (kh, kw)).view(B, kh * kw, H * W) > 0
    centre = (kh * kw) // 2
    nv[:, centre] = False
    d = (nb - xyz.view(B, 3, 1, H * W)).norm(dim=1)
    d = torch.where(nv, d, torch.full_like(d, float("inf")))
    return d.min(1).values.view(B, 1, H, W)


def fitted_floor_height(xyz: torch.Tensor, valid: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Height above a floor plane re-fitted per scan, (B, 1, H, W).

    Starts from the calibrated plane, then least-squares fits n . p = c to the returns
    near it, tightening the band each pass. This removes the robot's pitch/roll and
    the local floor slope, so residuals measure sensor noise, not pose or terrain.
    """
    h0 = floor_height(xyz)
    out = torch.zeros_like(h0)
    for b in range(xyz.shape[0]):
        p = xyz[b].flatten(1).T  # (HW, 3)
        v = valid[b].flatten()
        h = h0[b].flatten()
        for band in (0.15, 0.08, 0.05)[:iters]:
            sel = v & (h.abs() < band)
            if sel.sum() < 50:
                break
            q = p[sel]
            centroid = q.mean(0)
            # Normal = smallest singular vector; orient it like FLOOR_NORMAL.
            n = torch.linalg.svd(q - centroid, full_matrices=False).Vh[-1]
            ref = torch.tensor(FLOOR_NORMAL, device=p.device, dtype=p.dtype)
            n = n if torch.dot(n, ref) > 0 else -n
            h = (centroid - p) @ n
        out[b] = h.view(1, *xyz.shape[-2:])
    return out


@torch.no_grad()
def artifact_stats(depth: torch.Tensor, isolated_m: float = 0.3, near_m: float = 4.0) -> dict[str, float]:
    """Pooled artifact statistics of a batch of range images (B, 1, H, W).

    Floor statistics use a per-scan fitted plane and only returns within `near_m`,
    where the floor is continuous, so points below it are mostly sensor artifacts
    (multipath), not lower terrain.
    """
    valid = depth > 0
    n = valid.sum().clamp(min=1)
    xyz = to_xyz(depth)
    h = fitted_floor_height(xyz, valid)[valid]
    nn = nearest_neighbour(xyz, valid)[valid]
    d = depth[valid]
    near = d < near_m
    near_floor = h.abs() < 0.15
    hf = h[near_floor & near]
    mad = (hf - hf.median()).abs().median().item() * 1.4826 if hf.numel() else float("nan")
    return {
        "fill": valid.float().mean().item(),
        "floor_frac": near_floor.float().mean().item(),
        "floor_sigma_m": mad,                                         # range noise on the floor
        "below_floor_frac": (near & (h < -0.10)).float().sum().item() / near.float().sum().clamp(min=1).item(),
        "deep_below_floor_frac": (near & (h < -0.30)).float().sum().item() / near.float().sum().clamp(min=1).item(),
        "floor_tail_frac": (near_floor & near & (h.abs() > 0.06)).float().sum().item()
        / (near_floor & near).float().sum().clamp(min=1).item(),     # heavy-tailed floor noise
        "isolated_frac": (nn > isolated_m).float().mean().item(),     # any isolated return
        # Isolated and off the floor: mid-air ghosts. (Isolated floor returns are just
        # sparse far sampling, which the sim has more of.)
        "floater_frac": ((nn > isolated_m) & (h > 0.10)).float().mean().item(),
        "nn_rel_p90": torch.quantile((nn / d).clamp(max=10.0)[:200_000], 0.9).item(),
        "mean_depth": d.mean().item(),
        "far_10m_frac": (d > 10).float().mean().item(),
        "near_1m_frac": (d < 1).float().mean().item(),
        "num_returns": int(n.item()),
    }


def artifact_stats_batched(depth: torch.Tensor, batch_size: int = 32, device=None) -> dict[str, float]:
    """artifact_stats over a large set in batches, pooled by return count."""
    rows = [artifact_stats(depth[i:i + batch_size].to(device)) for i in range(0, len(depth), batch_size)]
    w = torch.tensor([float(r["num_returns"]) for r in rows])
    w = w / w.sum().clamp(min=1)
    out = {k: float(sum(wi * r[k] for wi, r in zip(w.tolist(), rows))) for k in rows[0] if k != "num_returns"}
    out["num_returns"] = int(sum(r["num_returns"] for r in rows))
    return out


@torch.no_grad()
def inject(depth: torch.Tensor, cfg: ArtifactConfig, generator: torch.Generator | None = None):
    """Corrupt clean range images (B, 1, H, W). Returns (depth, labels uint8 (B, 1, H, W))."""
    g = generator
    dev = depth.device

    def rand(*shape):
        return torch.rand(*shape, generator=g, device=dev)

    out = depth.clone()
    labels = torch.zeros_like(depth, dtype=torch.uint8)
    valid = depth > 0

    # Mixed pixels: a return whose vertical or horizontal neighbour is a much farther
    # (or empty-but-surrounded) surface gets a depth between the two.
    if cfg.mixed_prob > 0:
        jumps = []
        for dim, shift in ((2, 1), (2, -1), (3, 1), (3, -1)):
            nb = torch.roll(depth, shifts=shift, dims=dim)
            jumps.append(torch.where((nb > 0) & valid & (nb - depth > cfg.mixed_jump), nb, torch.zeros_like(nb)))
        far = torch.stack(jumps).amax(0)
        sel = (far > 0) & (rand(*depth.shape) < cfg.mixed_prob)
        a = rand(*depth.shape)
        out = torch.where(sel, depth + a * (far - depth), out)
        labels[sel] = MIXED

    # Multipath: push a return back along its ray.
    if cfg.multipath_prob > 0:
        sel = valid & (labels == CLEAN) & (rand(*depth.shape) < cfg.multipath_prob)
        lo, hi = cfg.multipath_scale
        out = torch.where(sel, depth * (lo + (hi - lo) * rand(*depth.shape)), out)
        labels[sel] = MULTIPATH

    # Range noise on every remaining return.
    if cfg.noise_abs > 0 or cfg.noise_rel > 0:
        sigma = cfg.noise_abs + cfg.noise_rel * depth
        if cfg.noise_tail_prob > 0:
            tail = rand(*depth.shape) < cfg.noise_tail_prob
            sigma = torch.where(tail, sigma + cfg.noise_tail_sigma, sigma)
        dn = torch.randn(depth.shape, generator=g, device=dev) * sigma
        keep = valid & (labels == CLEAN)
        out = torch.where(keep, out + dn, out)
        labels[keep & (dn.abs() > 0.05)] = NOISE

    # Raydrop, range dependent.
    if cfg.drop_base > 0 or cfg.drop_range > 0:
        p = cfg.drop_base + cfg.drop_range * depth / cfg.max_depth
        sel = valid & (rand(*depth.shape) < p)
        out = torch.where(sel, torch.zeros_like(out), out)
        labels[sel] = DROPPED

    # Floaters: mid-air returns on random rays, nearer than whatever is there.
    if cfg.floater_rate > 0:
        B = depth.shape[0]
        per = (valid.flatten(1).sum(1).float() * cfg.floater_rate).round().long()
        sel = torch.zeros_like(valid)
        flat = sel.view(B, -1)
        for b in range(B):
            k = int(per[b])
            if k:
                idx = torch.randint(0, flat.shape[1], (k,), generator=g, device=dev)
                flat[b, idx] = True
        surface = torch.where(valid, depth, torch.full_like(depth, cfg.floater_max_range))
        top = torch.minimum(surface * 0.9, torch.full_like(depth, cfg.floater_max_range))
        top = top.clamp(min=cfg.min_depth + 0.05)
        fd = cfg.min_depth + rand(*depth.shape) * (top - cfg.min_depth)
        out = torch.where(sel, fd, out)
        labels[sel] = FLOATER

    out = torch.where((out >= cfg.min_depth) & (out <= cfg.max_depth), out, torch.zeros_like(out))
    return out, labels


def _near(query: torch.Tensor, cloud: torch.Tensor, tol: float, chunk: int = 4096) -> torch.Tensor:
    """For each query point (N, 3): is any cloud point (M, 3) within tol (m)?"""
    if len(query) == 0:
        return torch.zeros(0, dtype=torch.bool, device=query.device)
    if len(cloud) == 0:
        return torch.zeros(len(query), dtype=torch.bool, device=query.device)
    return torch.cat([torch.cdist(q, cloud).amin(1) <= tol for q in query.split(chunk)])


@torch.no_grad()
def ghost_metrics(pred: torch.Tensor, noisy: torch.Tensor, clean: torch.Tensor, target: torch.Tensor,
                  labels: torch.Tensor, tol: float = 0.15) -> dict[str, float]:
    """How well a translation undid injected artifacts, judged on 3D points, pooled over a batch.

    A model that redraws the scene in the target's pattern does not keep input pixels,
    so pixel-exact checks would score every input point as removed. Instead:

    removed_<type>  share of injected floater / mixed / multipath points with no output
                    point within `tol` (only ghosts with no target point within `tol`
                    count, so a ghost that happens to land on a real surface is skipped)
    refilled_dropped  share of dropped points (on a target surface) that the output covers
    kept_clean      share of untouched input points on a target surface that the output
                    covers; 1 - kept_clean is the false-removal rate
    """
    xp, xn, xc, xt = to_xyz(pred), to_xyz(noisy), to_xyz(clean), to_xyz(target)
    counts: dict[str, list[float]] = {}

    def add(key, hits):
        c = counts.setdefault(key, [0.0, 0.0])
        c[0] += float(hits.sum())
        c[1] += float(hits.numel())

    for b in range(pred.shape[0]):
        cloud_p = xp[b].flatten(1).T[(pred[b] > 0).flatten()]
        cloud_t = xt[b].flatten(1).T[(target[b] > 0).flatten()]
        lab = labels[b].flatten()
        pts_n = xn[b].flatten(1).T
        pts_c = xc[b].flatten(1).T
        for code in (FLOATER, MIXED, MULTIPATH):
            q = pts_n[(lab == code) & (noisy[b] > 0).flatten()]
            q = q[~_near(q, cloud_t, tol)]
            add(f"removed_{LABEL_NAMES[code]}", ~_near(q, cloud_p, tol))
        q = pts_c[(lab == DROPPED) & (clean[b] > 0).flatten()]
        q = q[_near(q, cloud_t, tol)]
        add("refilled_dropped", _near(q, cloud_p, tol))
        q = pts_c[(lab <= NOISE) & (clean[b] > 0).flatten()]
        q = q[_near(q, cloud_t, tol)]
        add("kept_clean", _near(q, cloud_p, tol))
    return {k: (h / n if n else math.nan) for k, (h, n) in counts.items()}
