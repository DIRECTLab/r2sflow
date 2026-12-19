#!/usr/bin/env python3
"""Reflow data for a conditional real->sim model: (noise seed, condition, teacher output).

Rectified-flow reflow (Liu et al., ICLR 2023) straightens a flow model's
trajectories so it needs fewer integration steps. Draw noise x0 and integrate the
trained ("1-RF") teacher from it with many steps to get x1. Then retrain on
exactly those couplings: train.py --init_ckpt <teacher> --sample_dir <this out>.
That is the repo's unconditional reflow path, extended here to carry the
condition image.

For each training pair, and for each of --draws noise draws, this writes:

    <out>/sample_<seed:010d>.pth   {"depth": teacher output, "cond_depth": condition}
                                   metric depth (1, H, W) float32

The noise is regenerated in training from the seed with
r2flow.utils.training.restore_x_0, the same call used here, so x0 matches
exactly. If the teacher was trained with injected artifacts
(training.cond_artifacts), the same preset is applied to each condition with a
fixed per-sample seed and the corrupted condition is saved. Training then sees the
same condition the teacher mapped.

    python tools/make_reflow_data.py --ckpt <teacher .pth> --pairs <pair dir> \\
        --out <dir> --steps 32 --draws 1 --bf16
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
from r2flow.utils.training import PairedScans, restore_x_0  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True, help="teacher: a conditional 1-RF checkpoint")
    p.add_argument("--pairs", type=Path, required=True, help="pair dir (its train split is used)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32, help="Euler steps for the teacher")
    p.add_argument("--draws", type=int, default=1, help="noise draws per training pair")
    p.add_argument("--inject", default=None,
                   help="artifact preset for the conditions (default: the teacher's training.cond_artifacts)")
    p.add_argument("--limit", type=int, default=None, help="training pairs to use (smoke tests)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed-base", type=int, default=1_000_000_000, help="seeds are seed_base + index")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    model, lidar_utils, cfg = setup_model(args.ckpt, device=device)
    assert model.cond_channels > 0, "the teacher must be a conditional model"
    preset = args.inject if args.inject is not None else getattr(cfg.training, "cond_artifacts", "")
    acfg = artifacts.get_config(preset)
    if acfg is not None:
        acfg.min_depth, acfg.max_depth = lidar_utils.min_depth, lidar_utils.max_depth

    pairs = PairedScans(args.pairs, split="train")
    n = len(pairs) if args.limit is None else min(args.limit, len(pairs))
    jobs = [(i, d) for i in range(n) for d in range(args.draws)][args.shard::args.num_shards]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"teacher {args.ckpt}\n  source={cfg.flow.source} inject={preset or 'none'} steps={args.steps}"
          f"\n  {n} pairs x {args.draws} draws -> {len(jobs)} samples (shard {args.shard}/{args.num_shards})",
          flush=True)

    written = 0
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start:start + args.batch_size]
        seeds = torch.tensor([args.seed_base + i * args.draws + d for i, d in batch])
        todo = [k for k, s in enumerate(seeds.tolist()) if not (args.out / f"sample_{s:010d}.pth").exists()]
        if not todo:
            continue
        batch, seeds = [batch[k] for k in todo], seeds[todo]
        cond_depth = torch.stack([pairs[i]["cond_depth"] for i, _ in batch]).to(device)
        if acfg is not None:
            noisy = []
            for k, s in enumerate(seeds.tolist()):
                g = torch.Generator(device=device).manual_seed(s)
                noisy.append(artifacts.inject(cond_depth[k:k + 1], acfg, g)[0])
            cond_depth = torch.cat(noisy)
        cond = flow.encode(lidar_utils, cond_depth, None, cfg.data.data_format, False)
        x0 = restore_x_0(seeds, (1, *cond.shape[2:]), device)
        if cfg.flow.source == "bridge":
            x0 = cond[:, :1] + cfg.flow.bridge_sigma * x0

        def velocity(t, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                return model(t, x, cond=cond).float()

        with torch.no_grad():
            x1 = flow.euler_trajectory(velocity, x0, num_steps=args.steps)[-1]
        depth = flow.decode(lidar_utils, x1, cfg.data.data_format, False)[0]
        for k, s in enumerate(seeds.tolist()):
            torch.save({"depth": depth[k].float().cpu(), "cond_depth": cond_depth[k].float().cpu()},
                       args.out / f"sample_{s:010d}.pth")
        written += len(batch)
        if (start // args.batch_size) % 10 == 0:
            print(f"  {start + len(batch)}/{len(jobs)}", flush=True)

    meta = {"teacher": str(args.ckpt), "pairs": str(args.pairs), "steps": args.steps, "draws": args.draws,
            "inject": preset, "source": cfg.flow.source, "num_pairs": n, "seed_base": args.seed_base}
    (args.out / f"meta_shard{args.shard}.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {written} samples to {args.out}")


if __name__ == "__main__":
    main()
