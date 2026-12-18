#!/usr/bin/env python3
"""Train a range-image semantic segmenter (RangeNet) on the hospital-sim grid pairs.

Labels come from <pairs>/labels/<stem>.npy (tools/label_grid_scans.py, then
tools/make_render_pairs.py --labels-for). The input is one or more of
(each training sample draws one of them at random):

    dense         the clean dense-grid target, depth_sim (what the real->sim model aims for)
    inj*          the L2 scan, seg_inputs/inj* (tools/make_seg_inputs.py; inj_clean = no artifacts)
    r2sim_<name>  that scan translated by a real->sim model, seg_inputs/r2sim_<name>
    dropout       depth_sim with random raydrop (40-95% of returns removed); a robustness
                  baseline that needs no real->sim model

Training labels follow the input's geometry: on dense / r2sim / dropout inputs every
return gets the ground-truth label of its pixel. On the sparse injected input a
return keeps the label only where it agrees with the ground-truth depth
(5% + 10 cm); ghosts and floaters are ignored.

Raw label ids (tools/semantic_classes.py) are mapped onto the classes of --task:
nav (7 coarse classes, person -> ignore) or human (ignore / background / person).

    python tools/train_seg.py --pairs <pair dir> --inputs dense --out logs/seg/<run>/dense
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

from r2flow.metrics.models import rangenet as rn  # noqa: E402
from r2flow.utils.artifacts import ray_directions  # noqa: E402
from semantic_classes import IGNORE, RAW_CLASSES, TASKS  # noqa: E402

PRETRAINED = {21: "darknet21", 53: "darknet53-1024"}
MIN_DEPTH, MAX_DEPTH = 0.5, 30.0


def load_input(pairs: Path, f: dict, kind: str) -> np.ndarray:
    stem = Path(f["file_name"]).stem
    if kind in ("dense", "dropout"):
        return np.load(pairs / f["file_name"])["depth_sim"][0].astype(np.float32)
    return np.load(pairs / "seg_inputs" / kind / f"{stem}.npy").astype(np.float32)


def input_labels(depth: np.ndarray, gt_depth: np.ndarray, gt_labels: np.ndarray, kind: str) -> np.ndarray:
    lab = np.where(depth > 0, gt_labels, IGNORE).astype(np.int64)
    if kind.startswith("inj"):
        agree = np.abs(depth - gt_depth) <= 0.05 * gt_depth + 0.10
        lab[~agree] = IGNORE
    return lab


class SegPairs(Dataset):
    def __init__(self, pairs: Path, split: str, inputs: list[str], augment: bool, task: str = "nav"):
        self.pairs, self.inputs, self.augment = pairs, inputs, augment
        self.lut = TASKS[task]["lut"]
        self.frames = [f for f in json.loads((pairs / "frames.json").read_text()) if f["split"] == split]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = self.frames[i]
        rng = np.random.default_rng() if self.augment else np.random.default_rng(i)
        kind = self.inputs[rng.integers(len(self.inputs))]
        gt_labels = self.lut[np.load(self.pairs / "labels" / (Path(f["file_name"]).stem + ".npy"))]
        gt_depth = np.load(self.pairs / f["file_name"])["depth_sim"][0].astype(np.float32)
        depth = gt_depth.copy() if kind in ("dense", "dropout") else load_input(self.pairs, f, kind)
        if kind == "dropout":
            depth[rng.random(depth.shape) < rng.uniform(0.4, 0.95)] = 0
        labels = input_labels(depth, gt_depth, gt_labels, kind)
        if self.augment:
            shift = int(rng.integers(depth.shape[1]))
            depth, labels = np.roll(depth, shift, 1), np.roll(labels, shift, 1)
            if rng.random() < 0.5:
                depth, labels = depth[:, ::-1].copy(), labels[:, ::-1].copy()
        return torch.from_numpy(depth)[None], torch.from_numpy(labels)


def make_input(depth: torch.Tensor, preprocess) -> torch.Tensor:
    """(B, 1, H, W) metric depth -> normalised (range, x, y, z, remission), 0 where empty."""
    valid = (depth > 0).float()
    xyz = depth * ray_directions(*depth.shape[-2:], device=depth.device)[None]
    remission = torch.full_like(depth, float(preprocess.transforms.mean[4]))  # no remission: its mean
    return preprocess(torch.cat([depth, xyz, remission], 1), mask=valid)


def build_model(backbone: int, pretrained: bool, device, num_classes: int):
    if pretrained:
        url = rn._get_rangenet_official_url(PRETRAINED[backbone])
        state, preprocess, cfg = rn._download_pretrained_weights(url)
        model = rn.RangeNet(inputs=cfg["inputs"], num_classes=num_classes, backbone=cfg["backbone"])
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert all(k.startswith("head.") for k in missing) and not unexpected, (missing, unexpected)
    else:
        inputs = {"range": True, "xyz": True, "remission": True, "mask": False}
        model, preprocess = rn.RangeNet(inputs=inputs, num_classes=num_classes, backbone=backbone), rn.PreProcess()
    return model.to(device), preprocess.to(device)


def lovasz_softmax(probs: torch.Tensor, labels: torch.Tensor, ignore: int) -> torch.Tensor:
    """Lovasz-softmax loss (Berman et al. 2018) over the classes present, ignoring `ignore`."""
    C = probs.shape[1]
    probs = probs.permute(0, 2, 3, 1).reshape(-1, C)
    labels = labels.reshape(-1)
    keep = labels != ignore
    probs, labels = probs[keep], labels[keep]
    losses = []
    for c in range(C):
        if c == ignore:
            continue
        fg = (labels == c).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs[:, c]).abs()
        errors, order = torch.sort(errors, descending=True)
        fg = fg[order]
        inter = fg.sum() - fg.cumsum(0)
        union = fg.sum() + (1 - fg).cumsum(0)
        jaccard = 1 - inter / union
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
        losses.append(torch.dot(errors, jaccard))
    return torch.stack(losses).mean() if losses else probs.sum() * 0


def class_weights(pairs: Path, task: str = "nav") -> torch.Tensor:
    share = json.loads((pairs / "labels" / "stats.json").read_text())["pixel_share"]
    t = TASKS[task]
    freq = torch.zeros(len(t["classes"]), dtype=torch.float64)
    for raw, name in enumerate(RAW_CLASSES):
        freq[int(t["lut"][raw])] += share.get(name, 0.0)
    freq = freq.float().clamp(min=1e-4)
    w = 1 / freq.sqrt()
    w[IGNORE] = 0
    return w / w[1:].mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--inputs", nargs="+", default=["dense"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", type=int, choices=(21, 53), default=21)
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lovasz", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--task", choices=sorted(TASKS), default="nav")
    args = p.parse_args()
    classes = TASKS[args.task]["classes"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    model, preprocess = build_model(args.backbone, bool(args.pretrained), device, len(classes))
    data = SegPairs(args.pairs, "train", args.inputs, augment=True, task=args.task)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, persistent_workers=True,
                        worker_init_fn=lambda w: np.random.seed(args.seed * 1000 + w))
    weights = class_weights(args.pairs, args.task).to(device)
    print(f"task {args.task}: classes {classes}, CE weights {[round(float(w), 2) for w in weights]}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(i / args.iters, 1.0))))
    print(f"{len(data)} training frames, inputs {args.inputs}, RangeNet{args.backbone} "
          f"pretrained={bool(args.pretrained)}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params",
          flush=True)
    it, t0, log = 0, time.time(), []
    model.train()
    while it < args.iters:
        for depth, labels in loader:
            depth, labels = depth.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(make_input(depth, preprocess))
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
                "classes": classes, "task": args.task}, args.out / "model.pth")
    (args.out / "train_log.json").write_text(json.dumps(log, indent=0))
    print(f"saved {args.out / 'model.pth'}", flush=True)


if __name__ == "__main__":
    main()
