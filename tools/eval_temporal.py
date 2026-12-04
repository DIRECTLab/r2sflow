#!/usr/bin/env python3
"""Temporal consistency of a real->sim model, frame by frame, against inference options.

Sequences:
  sim   held-out dense-grid test episodes (tools/make_temporal_index.py poses), inputs
        corrupted with --inject (seeded per frame, identical for every method), with
        ground truth;
  real  the go2_common_real test split in time order (339 windows, 0.13 s apart).
        The bag has no /tf, so the motion between windows comes from ICP on the raw
        input points (cached in --out).

Methods (comma-separated --methods):
  fresh          new Gaussian noise every frame (what the node does today)
  fixed          one noise draw reused for every frame
  warm:<t0>      start from the previous output warped into this frame, noised to
                 t0 with the fixed noise, then integrate t0 -> 1 in --warm-steps
  filter         fixed, then drop returns with no support in the warped previous
                 output (3x3, 5% + 10 cm); pixels the previous frame did not cover stay
  ema            filter, then average returns that agree with the previous fused output
  For a model with two condition channels (train.py --temporal prevcond), the second
  channel is always its own previous output, warped (empty on a chain's first frame).

Per method: flicker (r2flow.utils.temporal.temporal_metrics between consecutive
outputs, previous moved by the true motion), accuracy against the sim ground truth
(eval_real2sim.paired_metrics), real artifact statistics and latency per frame
(batch 1, warp and filtering included). The same flicker metrics on the ground-truth
and input sequences are the reference: a model cannot be steadier than the scene.

    python tools/eval_temporal.py --ckpt <model .pth> --pairs <dense-grid pair dir> \\
        --methods fresh,fixed,warm:0.5,filter,ema --inject l2_ghosts --bf16 --out <dir> --label <name>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lidar_grid  # noqa: E402
import r2flow.utils.flow as flow  # noqa: E402
from eval_real2sim import mean_dict, paired_metrics  # noqa: E402
from r2flow.utils import artifacts, temporal  # noqa: E402
from r2flow.utils.inference import setup_model  # noqa: E402


def support_filter(d: torch.Tensor, w: torch.Tensor, rel: float = 0.05, abs_m: float = 0.10) -> torch.Tensor:
    """Keep returns of d (1,1,H,W) with a return of w within rel*d + abs_m in their 3x3
    window, or with no return of w in that window at all (nothing to check against)."""
    pad = F.pad(F.pad(w, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
    nb = F.unfold(pad, 3).view(1, 9, *d.shape[-2:])
    has = nb > 0
    diff = torch.where(has, (nb - d).abs(), torch.full_like(nb, float("inf"))).min(1, keepdim=True).values
    keep = (d > 0) & ((diff < rel * d + abs_m) | ~has.any(1, keepdim=True))
    return d * keep


class Runner:
    def __init__(self, model, lidar_utils, cfg, args, device):
        self.model, self.lu, self.cfg, self.args, self.device = model, lidar_utils, cfg, args, device
        self.kw = dict(min_depth=lidar_utils.min_depth, max_depth=lidar_utils.max_depth)
        self.two = getattr(model, "cond_channels", 1) == 2

    def integrate(self, x, cond, t_start, steps):
        def velocity(t, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.bf16):
                return self.model(t, x, cond=cond).float()

        with torch.no_grad():
            x = flow.euler_trajectory(velocity, x, num_steps=steps, t_start=t_start)[-1]
        return flow.decode(self.lu, x, self.cfg.data.data_format, False)[0]

    def run(self, seq, method: str, seed: int = 0):
        """seq: list of (cond_depth (1,1,H,W) on device, T_prev (4,4) or None). Returns outputs, latencies."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        H, W = seq[0][0].shape[-2:]
        fixed = torch.randn((1, 1, H, W), generator=g, device=self.device)
        prev_out = prev_raw = None
        outs, lat = [], []
        for cond_depth, T in seq:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            T = None if prev_out is None else T
            cond = flow.encode(self.lu, cond_depth, None, self.cfg.data.data_format, False)
            if self.two:
                pc = torch.zeros_like(cond_depth) if T is None else temporal.fill_holes(
                    temporal.warp_depth(prev_out, T, **self.kw))
                cond = torch.cat([cond, temporal.to_norm(pc, **self.kw)], dim=1)
            noise = torch.randn((1, 1, H, W), generator=g, device=self.device) if method == "fresh" else fixed
            if self.cfg.flow.source == "bridge":  # x0 = input + sigma * noise
                noise = cond[:, :1] + self.cfg.flow.bridge_sigma * noise
            if method.startswith("warm:") and T is not None:
                t_start = float(method.split(":")[1])
                xp = temporal.to_norm(temporal.fill_holes(temporal.warp_depth(prev_out, T, **self.kw)), **self.kw)
                out = self.integrate((1 - t_start) * noise + t_start * xp, cond, t_start, self.args.warm_steps)
            else:
                out = self.integrate(noise, cond, 0.0, self.args.steps)
            raw = out
            if method in ("filter", "ema") and T is not None:
                out = support_filter(out, temporal.warp_depth(prev_raw, T, **self.kw))
                if method == "ema":
                    wf = temporal.warp_depth(prev_out, T, **self.kw)
                    agree = (out > 0) & (wf > 0) & ((out - wf).abs() < 0.05 * out + 0.10)
                    out = torch.where(agree, 0.5 * (out + wf), out)
            torch.cuda.synchronize()
            lat.append(1000 * (time.perf_counter() - t0))
            outs.append(out)
            prev_out, prev_raw = out, raw
        return outs, lat


def flicker(outs, seq, gen) -> dict:
    rows = [temporal.temporal_metrics(outs[i - 1], outs[i], seq[i][1], max_points=8192, gen=gen)
            for i in range(1, len(outs)) if seq[i][1] is not None]
    return mean_dict(rows)


def sim_sequences(args, device):
    frames = json.loads((args.pairs / "frames.json").read_text())
    ti = np.load(args.pairs / "temporal.npz")
    acfg = artifacts.get_config(args.inject)
    if acfg is not None:
        acfg.min_depth, acfg.max_depth = 0.5, 30.0
    by_ep = {}
    for i, f in enumerate(frames):
        if f["split"] == "test":
            by_ep.setdefault(f["episode"], []).append(i)
    seqs, gts = [], []
    for ep, idx in sorted(by_ep.items()):
        idx = sorted(idx, key=lambda i: frames[i]["sim_sample_id"])[args.sim_skip:args.sim_skip + args.max_frames]
        seq, gt = [], []
        for i in idx:
            data = np.load(args.pairs / frames[i]["file_name"])
            cond = torch.from_numpy(data["depth_pr"])[None].to(device)
            if acfg is not None:
                g = torch.Generator(device=device).manual_seed(40_000 + frames[i]["sim_sample_id"])
                cond, _ = artifacts.inject(cond, acfg, g)
            j = int(ti["prev"][i])
            T = torch.from_numpy(temporal.grid_transform(ti["pose"][j], ti["pose"][i])).float().to(device) \
                if j >= 0 else None
            seq.append((cond, T))
            gt.append(torch.from_numpy(data["depth_sim"])[None].to(device))
        seqs.append(seq)
        gts.append(gt)
    return seqs, gts


def real_sequence(args, device):
    root = Path("r2flow/data") / args.real / "dataset"
    frames = [f for f in json.loads((root / "frames.json").read_text()) if f["split"] == "test"]
    frames = sorted(frames, key=lambda f: f["t_ref"])[: args.max_real]
    grid = lidar_grid.RayGrid(64, 1024, 0.0, -24.0)
    self_mask = lidar_grid.load_self_mask(args.self_mask) if args.self_mask else None
    clouds, depths = [], []
    for f in frames:
        xyz, _ = lidar_grid.load_scan(root / "velodyne_points" / "data" / f["file_name"])
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(r > 0.5) & (r < 30.0)]
        if self_mask is not None:
            xyz = lidar_grid.apply_self_mask(grid, xyz, *self_mask)
        clouds.append(xyz)
        depths.append(grid.project(xyz, np.zeros(len(xyz)), 0.5, 30.0)[..., lidar_grid.CH_DEPTH])
    cache = args.out / ("real_icp_selfmask.npy" if self_mask is not None else "real_icp.npy")
    if cache.exists() and len(np.load(cache)) == len(frames):
        Ts = np.load(cache)
    else:
        Ts = np.stack([np.eye(4)] + [temporal.icp(clouds[k - 1], clouds[k]) for k in range(1, len(frames))])
        np.save(cache, Ts)
    seq = [(torch.from_numpy(d).float()[None, None].to(device),
            None if k == 0 else torch.from_numpy(Ts[k]).float().to(device)) for k, d in enumerate(depths)]
    motion = np.linalg.norm(Ts[1:, :3, 3], axis=1)
    return seq, {"icp_motion_median_m": float(np.median(motion)), "icp_motion_p95_m": float(np.percentile(motion, 95))}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--pairs", type=Path, required=True, help="dense-grid pair dir with temporal.npz")
    p.add_argument("--real", default="go2_common_real")
    p.add_argument("--methods", default="fresh,fixed,warm:0.5,filter,ema")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--warm-steps", type=int, default=2)
    p.add_argument("--inject", default="l2_ghosts")
    p.add_argument("--max-frames", type=int, default=300, help="per sim test episode")
    p.add_argument("--sim-skip", type=int, default=0)
    p.add_argument("--max-real", type=int, default=339)
    p.add_argument("--self-mask", type=Path, default=None,
                   help="tools/make_self_mask.py output: drop the robot's own body from the real inputs")
    p.add_argument("--save-real", action="store_true", help="save real output sequences (float16 npz)")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)

    model, lidar_utils, cfg = setup_model(args.ckpt, device=device)
    runner = Runner(model, lidar_utils, cfg, args, device)
    sims, gts = sim_sequences(args, device)
    real, real_info = real_sequence(args, device)
    print(f"{args.label}: {sum(map(len, sims))} sim frames in {len(sims)} episodes, {len(real)} real frames, "
          f"{real_info}", flush=True)

    report = {"label": args.label, "ckpt": str(args.ckpt), "self_mask": str(args.self_mask or ""), "steps": args.steps, "warm_steps": args.warm_steps,
              "inject": args.inject, "real_motion": real_info, "reference": {}, "methods": {}}
    report["reference"]["sim ground truth"] = mean_dict(
        [flicker(gt, seq, gen) for gt, seq in zip(gts, sims)])
    report["reference"]["sim input"] = mean_dict(
        [flicker([c for c, _ in seq], seq, gen) for seq in sims])
    report["reference"]["real input"] = flicker([c for c, _ in real], real, gen)
    real_raw = torch.cat([c for c, _ in real]).cpu()
    report["reference"]["real input"] |= artifacts.artifact_stats_batched(real_raw, device=device)

    for method in args.methods.split(","):
        sim_rows, acc_rows, lats = [], [], []
        for seq, gt in zip(sims, gts):
            outs, lat = runner.run(seq, method)
            sim_rows.append(flicker(outs, seq, gen))
            acc_rows += paired_metrics(torch.cat(outs), torch.cat(gt), lidar_utils, gen)
            lats += lat[3:]
        outs, lat = runner.run(real, method)
        lats += lat[3:]
        real_out = torch.cat(outs).cpu()
        stats = artifacts.artifact_stats_batched(real_out, device=device)
        res = {
            "sim_flicker": mean_dict(sim_rows),
            "sim_accuracy": {k: v for k, v in mean_dict(acc_rows).items()
                             if k in ("abs_rel", "chamfer_m", "fill_err", "ghost_rate", "miss_rate")},
            "real_flicker": flicker(outs, real, gen),
            "real_stats": {k: stats[k] for k in ("fill", "floater_frac", "floor_sigma_m", "near_1m_frac")},
            "latency_ms": {"mean": float(np.mean(lats)), "p95": float(np.percentile(lats, 95))},
        }
        report["methods"][method] = res
        print(f"  {method:10s} sim t_chamfer {res['sim_flicker']['t_chamfer_m']:.4f} "
              f"t_unsup {res['sim_flicker']['t_unsupported']:.4f} | acc chamfer {res['sim_accuracy']['chamfer_m']:.3f} "
              f"| real t_chamfer {res['real_flicker']['t_chamfer_m']:.4f} t_unsup {res['real_flicker']['t_unsupported']:.4f} "
              f"floater {res['real_stats']['floater_frac']:.4f} | {res['latency_ms']['mean']:.1f} ms", flush=True)
        if args.save_real:
            np.savez_compressed(args.out / f"{args.label}_real_{method.replace(':', '')}.npz",
                                depth=real_out.numpy().astype(np.float16))
        (args.out / f"{args.label}.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out / (args.label + '.json')}")


if __name__ == "__main__":
    main()
