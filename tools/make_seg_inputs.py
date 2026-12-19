#!/usr/bin/env python3
"""Inputs for the sim segmentation study: pseudo-real scans and their real->sim outputs.

For every pair in <pairs>/frames.json (one split or all):

    <pairs>/seg_inputs/inj/<stem>.npy          the L2 input (depth_pr) with real-sensor
                                               artifacts injected (--inject preset, seeded
                                               per frame: identical across runs and models)
    <pairs>/seg_inputs/r2sim_<name>/<stem>.npy that input translated by a real->sim model,
                                               --steps Euler steps, fixed noise per frame

All are metric depth (H, W) float16, 0 = no return. The injected input is written
once and reused, so every real->sim model sees exactly the same pseudo-real scan.

    python tools/make_seg_inputs.py --pairs <pair dir> --ckpt <real2sim .pth> --name b64_s1 --steps 1
    python tools/make_seg_inputs.py --pairs <pair dir> --inj-only        # just the injected inputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import r2flow.utils.flow as flow  # noqa: E402
from r2flow.utils import artifacts  # noqa: E402

INJECT_SEED = 50_000  # + sim_sample_id
NOISE_SEED = 60_000  # + sim_sample_id


def injected(pairs: Path, f: dict, acfg, device, name: str = "inj") -> np.ndarray:
    out = pairs / "seg_inputs" / name / (Path(f["file_name"]).stem + ".npy")
    if out.exists():
        return np.load(out).astype(np.float32)
    depth = torch.from_numpy(np.load(pairs / f["file_name"])["depth_pr"]).to(device)[None]
    g = torch.Generator(device=device).manual_seed(INJECT_SEED + f["sim_sample_id"])
    depth, _ = artifacts.inject(depth, acfg, g)
    d = depth[0, 0].cpu().numpy().astype(np.float16)
    np.save(out, d)
    return d.astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--name", default=None, help="output folder suffix, e.g. b64_s1")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--inj-only", action="store_true")
    p.add_argument("--inject", default="l2_ghosts", help="artifact preset name or JSON (r2flow/utils/artifacts.py)")
    p.add_argument("--inj-name", default="inj",
                   help="folder for the injected inputs; another name with another --inject gives a shifted "
                        "sensor for domain-gap tests (e.g. inj_harsh)")
    p.add_argument("--split", default="all", help="train, test or all")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    assert args.inj_only or (args.ckpt and args.name), "--ckpt and --name, or --inj-only"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acfg = artifacts.get_config(args.inject)
    frames = json.loads((args.pairs / "frames.json").read_text())
    items = [f for f in frames if args.split == "all" or f["split"] == args.split][args.shard::args.num_shards]
    (args.pairs / "seg_inputs" / args.inj_name).mkdir(parents=True, exist_ok=True)
    if args.inj_only:
        for i, f in enumerate(items):
            injected(args.pairs, f, acfg, device, args.inj_name)
            if i % 1000 == 0:
                print(f"  {i}/{len(items)}", flush=True)
        print("done", flush=True)
        return

    from r2flow.utils.inference import setup_model

    model, lidar_utils, cfg = setup_model(args.ckpt, device=device)
    model.eval()
    out = args.pairs / "seg_inputs" / f"r2sim_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    items = [f for f in items if not (out / (Path(f["file_name"]).stem + ".npy")).exists()]
    print(f"{len(items)} frames -> {out} ({args.steps} steps, source {cfg.flow.source})", flush=True)
    for start in range(0, len(items), args.batch_size):
        batch = items[start:start + args.batch_size]
        cond_depth = torch.stack([torch.from_numpy(injected(args.pairs, f, acfg, device, args.inj_name))[None]
                                  for f in batch]).to(device)
        cond = flow.encode(lidar_utils, cond_depth, None, cfg.data.data_format, False)
        noise = torch.stack([torch.randn((1, *cond.shape[2:]), generator=torch.Generator(device=device).manual_seed(
            NOISE_SEED + f["sim_sample_id"]), device=device) for f in batch])
        x0 = cond[:, :1] + cfg.flow.bridge_sigma * noise if cfg.flow.source == "bridge" else noise

        def velocity(t, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                return model(t, x, cond=cond).float()

        with torch.no_grad():
            x1 = flow.euler_trajectory(velocity, x0, num_steps=args.steps)[-1]
        depth = flow.decode(lidar_utils, x1, cfg.data.data_format, False)[0].cpu().numpy()
        for k, f in enumerate(batch):
            np.save(out / (Path(f["file_name"]).stem + ".npy"), depth[k, 0].astype(np.float16))
        if (start // args.batch_size) % 50 == 0:
            print(f"  {start + len(batch)}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
