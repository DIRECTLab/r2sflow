#!/usr/bin/env python3
"""Measure real-L2 artifacts against the L2 sim, and calibrate the synthetic ones.

Both datasets hold z-flipped sweeps on the common grid, from the same sensor pattern
(go2_common_real: the real bag; go2w_l2_sim: the Unitree_L2 emulation). So whatever
statistic differs between them is a real-sensor artifact (or the scene: the real bag
is not the hospital). See r2flow/utils/artifacts.py for the statistics.

    python tools/artifact_stats.py                         # real vs clean sim
    python tools/artifact_stats.py --config '{"noise_abs": 0.02}'   # + injected sim
    python tools/artifact_stats.py --search 200 --out logs/artifacts/calib.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import lidar_grid  # noqa: E402
from r2flow.utils import artifacts  # noqa: E402

# Statistics the calibration matches, with the scale each gap is measured in.
# Scene-dependent stats (depth distribution) are left out: the real bag is a small lab.
MATCH = {
    "floor_sigma_m": 0.01,
    "below_floor_frac": 0.005,
    "deep_below_floor_frac": 0.002,
    "floor_tail_frac": 0.01,
    "floater_frac": 0.002,
    "nn_rel_p90": 0.01,
    "fill": 0.005,
}


def load_depths(name: str, n: int, seed: int, split: str | None = None) -> torch.Tensor:
    d = ROOT / "r2flow" / "data" / name / "dataset"
    info = json.loads((d / "sensor_info.json").read_text())
    grid = lidar_grid.grid_from_sensor_info(info)
    frames = json.loads((d / "frames.json").read_text())
    if split:
        frames = [f for f in frames if f["split"] == split]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(frames), size=min(n, len(frames)), replace=False)
    out = []
    for i in sorted(pick):
        xyz, _ = lidar_grid.load_scan(d / "velodyne_points" / "data" / frames[i]["file_name"])
        img = grid.project(xyz.astype(np.float64), np.zeros(len(xyz)), info["min_depth"], info["max_depth"])
        out.append(img[..., lidar_grid.CH_DEPTH])
    return torch.from_numpy(np.stack(out)[:, None]).float()


def stats_batched(depth: torch.Tensor, bs: int = 32) -> dict:
    return artifacts.artifact_stats_batched(depth, bs, device=depth.device)


def gap(s: dict, ref: dict, keys=None) -> float:
    return float(sum(((s[k] - ref[k]) / v) ** 2 for k, v in MATCH.items() if keys is None or k in keys))


def injected_stats(sim: torch.Tensor, cfg: artifacts.ArtifactConfig, seed: int) -> dict:
    g = torch.Generator(device=sim.device).manual_seed(seed)
    noisy, labels = artifacts.inject(sim, cfg, g)
    s = stats_batched(noisy)
    for lab, name in artifacts.LABEL_NAMES.items():
        s[f"label_{name}"] = (labels == lab).float().sum().item() / max((sim > 0).sum().item(), 1)
    return s


def sample_config(rng, noise_only: bool = False) -> artifacts.ArtifactConfig:
    if noise_only:
        return artifacts.ArtifactConfig(
            noise_abs=float(rng.uniform(0.0, 0.06)),
            noise_rel=float(rng.uniform(0.0, 0.03)),
            noise_tail_prob=float(rng.uniform(0.0, 0.3)),
            noise_tail_sigma=float(rng.uniform(0.02, 0.3)),
        )
    return artifacts.ArtifactConfig(
        noise_abs=float(rng.uniform(0.0, 0.04)),
        noise_rel=float(rng.uniform(0.0, 0.02)),
        noise_tail_prob=float(rng.uniform(0.0, 0.2)),
        noise_tail_sigma=float(rng.uniform(0.02, 0.3)),
        drop_base=float(rng.uniform(0.0, 0.3)),
        drop_range=float(rng.uniform(0.0, 0.6)),
        floater_rate=float(rng.uniform(0.0, 0.05)),
        floater_max_range=float(rng.uniform(1.0, 6.0)),
        mixed_prob=float(rng.uniform(0.0, 0.6)),
        multipath_prob=float(rng.uniform(0.0, 0.05)),
        multipath_scale=(1.1, float(rng.uniform(1.2, 2.0))),
    )


def table(rows: dict[str, dict]) -> str:
    keys = list(next(iter(rows.values())).keys())
    lines = [f"{'':28s}" + "".join(f"{n[:16]:>17s}" for n in rows)]
    for k in keys:
        lines.append(f"{k:28s}" + "".join(f"{r.get(k, float('nan')):17.4f}" for r in rows.values()))
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", default="go2_common_real")
    p.add_argument("--sim", default="go2w_l2_sim")
    p.add_argument("--n", type=int, default=256, help="sweeps per dataset")
    p.add_argument("--config", default=None, help="artifact preset name or JSON to inject into the sim")
    p.add_argument("--search", type=int, default=0, help="random-search this many configs")
    p.add_argument("--refine", type=int, default=0, help="then perturb the best this many times")
    p.add_argument("--match", nargs="+", default=None, choices=sorted(MATCH),
                   help="only these statistics enter the gap (default: all of MATCH)")
    p.add_argument("--noise-only", action="store_true", help="search range-noise parameters only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    real = load_depths(args.real, args.n, args.seed).to(dev)
    sim = load_depths(args.sim, args.n, args.seed).to(dev)
    rows = {"real": stats_batched(real), "sim (clean)": stats_batched(sim)}
    report = {"stats": rows}

    if args.config:
        cfg = artifacts.get_config(args.config)
        rows["sim + injected"] = injected_stats(sim, cfg, args.seed)
        report["config"] = cfg.__dict__

    if args.search:
        rng = np.random.default_rng(args.seed)
        best = (gap(rows["sim (clean)"], rows["real"], args.match), artifacts.ArtifactConfig(noise_abs=0, noise_rel=0))
        print(f"clean sim gap {best[0]:.1f}", flush=True)
        for i in range(args.search):
            cfg = sample_config(rng, args.noise_only)
            gv = gap(injected_stats(sim, cfg, args.seed), rows["real"], args.match)
            if gv < best[0]:
                best = (gv, cfg)
                print(f"[{i}] gap {gv:.2f} {cfg}", flush=True)
        for i in range(args.refine):
            base = best[1].__dict__.copy()
            cfg = artifacts.ArtifactConfig(**{
                k: (tuple(v) if k == "multipath_scale" else
                    max(0.0, v * float(rng.uniform(0.7, 1.3)) + float(rng.normal(0, 0.002)))
                    if isinstance(v, float) and k not in ("min_depth", "max_depth", "mixed_jump") else v)
                for k, v in base.items()})
            gv = gap(injected_stats(sim, cfg, args.seed), rows["real"], args.match)
            if gv < best[0]:
                best = (gv, cfg)
                print(f"[refine {i}] gap {gv:.2f} {cfg}", flush=True)
        rows["sim + best"] = injected_stats(sim, best[1], args.seed)
        report["best_config"] = dict(best[1].__dict__)
        report["best_gap"] = best[0]
        # Held-out check: a different sample of sweeps and injection seed.
        sim2 = load_depths(args.sim, args.n, args.seed + 1).to(dev)
        real2 = load_depths(args.real, args.n, args.seed + 1).to(dev)
        report["heldout_gap"] = {"clean": gap(stats_batched(sim2), stats_batched(real2), args.match),
                                 "best": gap(injected_stats(sim2, best[1], args.seed + 1), stats_batched(real2),
                                             args.match)}

    print(table(rows))
    if "heldout_gap" in report:
        print("held-out gap", report["heldout_gap"])
        print("best config", json.dumps(report["best_config"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
