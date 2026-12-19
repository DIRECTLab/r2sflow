#!/usr/bin/env python3
"""A trained real->sim model's own output for every pair, for previous-frame conditioning.

A model conditioned on its previous output (train.py --temporal prevcond) sees,
at run time, that output warped into the current frame. Training it on warped
*ground truth* instead would teach it to trust a far cleaner hint than it will
get. So this runs the current single-frame model, at the live step count and with
the same injected artifacts it was trained with, over the pairs and saves

    <out>/<pair file_name stem>.npy   metric depth (1, H, W) float16

TemporalPairs (r2flow/utils/training.py) warps these into the next frame.

    python tools/make_teacher_outputs.py --ckpt <model .pth> --pairs <pair dir> \\
        --out <pair dir>/teacher_s4 --steps 4 --bf16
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
from r2flow.utils.inference import setup_model  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--inject", default=None, help="artifact preset (default: the model's cond_artifacts)")
    p.add_argument("--split", default="train", help="train, test or all")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args(argv)

    device = torch.device("cuda")
    model, lidar_utils, cfg = setup_model(args.ckpt, device=device)
    preset = args.inject if args.inject is not None else getattr(cfg.training, "cond_artifacts", "")
    acfg = artifacts.get_config(preset)
    if acfg is not None:
        acfg.min_depth, acfg.max_depth = lidar_utils.min_depth, lidar_utils.max_depth
    frames = json.loads((args.pairs / "frames.json").read_text())
    items = [f for f in frames if args.split == "all" or f["split"] == args.split][args.shard::args.num_shards]
    items = [f for f in items if not (args.out / (Path(f["file_name"]).stem + ".npy")).exists()]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} frames, steps={args.steps}, inject={preset or 'none'}", flush=True)

    for start in range(0, len(items), args.batch_size):
        batch = items[start:start + args.batch_size]
        cond_depth = torch.stack([torch.from_numpy(np.load(args.pairs / f["file_name"])["depth_pr"])
                                  for f in batch]).to(device)
        g = torch.Generator(device=device).manual_seed(30_000 + batch[0]["sim_sample_id"])
        if acfg is not None:
            cond_depth, _ = artifacts.inject(cond_depth, acfg, g)
        cond = flow.encode(lidar_utils, cond_depth, None, cfg.data.data_format, False)
        noise = torch.randn((cond.shape[0], 1, *cond.shape[2:]), generator=g, device=device)
        x0 = cond[:, :1] + cfg.flow.bridge_sigma * noise if cfg.flow.source == "bridge" else noise

        def velocity(t, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                return model(t, x, cond=cond).float()

        with torch.no_grad():
            x1 = flow.euler_trajectory(velocity, x0, num_steps=args.steps)[-1]
        depth = flow.decode(lidar_utils, x1, cfg.data.data_format, False)[0].cpu().numpy().astype(np.float16)
        for k, f in enumerate(batch):
            np.save(args.out / (Path(f["file_name"]).stem + ".npy"), depth[k])
        if (start // args.batch_size) % 20 == 0:
            print(f"  {start + len(batch)}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
