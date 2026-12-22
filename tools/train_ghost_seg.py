#!/usr/bin/env python3
"""Classify-and-delete baseline for ghost removal: RangeNet on the raw range image.

Pairs and labels from tools/ghost_pairs.py (<pairs>/<arm>/). The classifier sees
exactly what the flow model sees:

    strong   r1 (strongest return); classes none / keep / ghost
    dual     r1 and r2; classes none / keep r1 / keep r2 (r1 is a ghost) / drop

RangeNet's input is (range, x, y, z, remission) of r1, with the rays of the
dataset's grid (r2flow/utils/lidar.py SPHERICAL_RAY_ANGLES). The remission slot,
unused here, carries r2's log range in the dual arm (constant in the strong arm).
Deleting by prediction gives the output range image (tools/eval_ghost.py apply_classes).

    python tools/train_ghost_seg.py --pairs r2flow/data/ghost/fwl_pairs/strong \
        --dataset ghostfwl --out logs/ghost/study/fwl_strong/seg_s0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from r2flow.utils.lidar import SPHERICAL_RAY_ANGLES  # noqa: E402
from train_seg import build_model, lovasz_softmax  # noqa: E402

IGNORE = 0
CLASSES = {1: ["none", "keep", "ghost"], 2: ["none", "keep r1", "keep r2", "drop"]}
LOG_MAX = math.log1p(120.0)


class GhostPairs(Dataset):
    def __init__(self, pairs: Path, split: str, augment: bool, limit: int = 0):
        self.pairs, self.augment = pairs, augment
        self.frames = [f for f in json.loads((pairs / "frames.json").read_text()) if f["split"] == split]
        if limit:
            self.frames = self.frames[:: max(1, len(self.frames) // limit)][:limit]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = self.frames[i]
        cond = np.load(self.pairs / f["file_name"])["depth_pr"].astype(np.float32)
        labels = np.load(self.pairs / "labels" / (Path(f["file_name"]).stem + ".npy")).astype(np.int64)
        if self.augment and np.random.random() < 0.5:
            cond, labels = cond[..., ::-1].copy(), labels[..., ::-1].copy()
        return torch.from_numpy(cond), torch.from_numpy(labels)


def unit_rays(dataset: str, height: int, width: int, device) -> torch.Tensor:
    """(3, H, W) unit ray per pixel from the dataset's (elevation, azimuth) grid."""
    el, az = SPHERICAL_RAY_ANGLES[dataset](height, width, device=device)[0]
    return torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()])


def make_input(cond: torch.Tensor, preprocess, rays: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) raw returns -> normalised RangeNet input (range, xyz, remission)."""
    r1 = cond[:, :1]
    valid = (r1 > 0).float()
    xyz = r1 * rays[None]
    if cond.shape[1] > 1:
        slot = torch.log1p(cond[:, 1:2]) / LOG_MAX
    else:
        slot = torch.full_like(r1, float(preprocess.transforms.mean[4]))
    return preprocess(torch.cat([r1, xyz, slot], 1), mask=valid)


def class_weights(data: GhostPairs, num_classes: int, n: int = 300) -> torch.Tensor:
    counts = np.zeros(num_classes)
    for i in np.linspace(0, len(data) - 1, min(n, len(data))).astype(int):
        counts += np.bincount(data[i][1].numpy().ravel(), minlength=num_classes)[:num_classes]
    freq = torch.tensor(counts / counts[1:].sum(), dtype=torch.float32).clamp(min=1e-4)
    w = 1 / freq.sqrt()
    w[IGNORE] = 0
    return w / w[1:].mean()


def seg_forward(model, x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    """RangeNet halves the width 5 times: pad it circularly to a multiple of 32, then crop."""
    W = x.shape[-1]
    pad = (-W) % mult
    if pad:
        x = torch.cat([x, x[..., :pad]], -1)
    return model(x)[..., :W]


def load_model(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model, pre = build_model(a["backbone"], False, device, len(ck["classes"]))
    model.load_state_dict(ck["model"])
    pre.load_state_dict(ck["preprocess"])
    return model.eval(), pre, a


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True, help="<ghost_pairs out>/<strong|dual>")
    p.add_argument("--dataset", required=True, help="ray grid key, e.g. ghostfwl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", type=int, choices=(21, 53), default=21)
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lovasz", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="train on this many frames (smoke tests)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    data = GhostPairs(args.pairs, "train", augment=True, limit=args.limit)
    cond0, _ = data[0]
    classes = CLASSES[cond0.shape[0]]
    rays = unit_rays(args.dataset, *cond0.shape[-2:], device)
    model, preprocess = build_model(args.backbone, bool(args.pretrained), device, len(classes))
    weights = class_weights(data, len(classes)).to(device)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, persistent_workers=True,
                        worker_init_fn=lambda w: np.random.seed(args.seed * 1000 + w))
    print(f"{len(data)} frames, classes {classes}, CE weights {[round(float(w), 2) for w in weights]}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = min(1000, args.iters // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(i / args.iters, 1.0))))
    it, t0, log = 0, time.time(), []
    model.train()
    while it < args.iters:
        for cond, labels in loader:
            cond, labels = cond.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = seg_forward(model, make_input(cond, preprocess, rays))
            logits = logits.float()
            ce = F.cross_entropy(logits, labels, weight=weights, ignore_index=IGNORE)
            loss = ce + args.lovasz * lovasz_softmax(logits.softmax(1), labels, IGNORE)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            it += 1
            if it % 500 == 0 or it == 1:
                log.append({"iter": it, "loss": float(loss), "ce": float(ce)})
                print(f"iter {it}/{args.iters} loss {float(loss):.4f} ce {float(ce):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if it >= args.iters:
                break
    torch.save({"model": model.state_dict(), "preprocess": preprocess.state_dict(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "classes": classes}, args.out / "model.pth")
    (args.out / "train_log.json").write_text(json.dumps(log, indent=0))
    print(f"saved {args.out / 'model.pth'}", flush=True)


if __name__ == "__main__":
    main()
