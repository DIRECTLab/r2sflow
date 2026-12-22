#!/usr/bin/env python3
"""Score ghost removal on the test frames of tools/ghost_pairs.py output.

Methods (--methods name=spec ...):
    identity              the raw strongest return, unchanged
    oracle                the clean target itself (sanity check: removal 1, keep 1)
    seg:<model.pth>       tools/train_ghost_seg.py classifier, deleting by its prediction
    flow:<ckpt>:<steps>   conditional flow model (bridge from r1), Euler steps, fixed noise

Per pixel, with tolerance tol(d) = 5% d + 10 cm (the flow model moves points slightly):
    removal         r1 is a ghost: the output has no return within tol of it
    (no 1 mm variant: inputs are stored as float16, coarser than 1 mm beyond ~2 m)
    keep            r1 is real (object, glass/mirror): the output is within tol of it
    keep_glass      the same over glass/mirror returns only
    recovery        r1 is a ghost with a real return behind it: the output lands on that
    hallucination   the clean target is empty: the output has a return not within tol of r1
                    (a retained ghost counts under removal instead)
    absrel          median |out - clean| / clean over pixels where both have a return
and in 3D on every --every-th frame: Chamfer (mean of both directions) and F1 at 10 cm
between the output and the clean cloud.

    python tools/eval_ghost.py --root r2flow/data/ghost/fwl_pairs --arm strong --dataset ghostfwl \
        --out logs/ghost/study/fwl_strong/eval --methods identity oracle seg=seg:<m.pth> b64_1=flow:<ckpt>:1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r2flow.utils.flow as flow  # noqa: E402
from ghost_pairs import GHOST, GLASS, REAL  # noqa: E402
from r2flow.utils.inference import setup_model  # noqa: E402
from train_ghost_seg import load_model, make_input, seg_forward, unit_rays  # noqa: E402

RANGES = [(0, 5), (5, 15), (15, 1e9)]
NOISE_SEED = 40_000


def tol(d):
    return 0.05 * d + 0.10


class Counter:
    def __init__(self):
        self.c = {}

    def add(self, key, num, den):
        n, d = self.c.get(key, (0, 0))
        self.c[key] = (n + int(num), d + int(den))

    def result(self):
        return {k: (n / d if d else None) for k, (n, d) in sorted(self.c.items())} | \
               {f"n_{k}": d for k, (n, d) in sorted(self.c.items())}


def score(out, m, cnt: Counter):
    r1, clean, l1 = m["r1"], m["clean"], m["lab1"]
    near_r1 = (out > 0) & (np.abs(out - r1) <= tol(r1))
    ghost = l1 == GHOST
    real = (l1 == REAL) | (l1 == GLASS)
    for (lo, hi) in [(0, 1e9)] + RANGES:
        sfx = "" if hi == 1e9 and lo == 0 else f"_{lo}-{hi:g}m"
        band = (r1 >= lo) & (r1 < hi)
        cnt.add("removal" + sfx, (ghost & band & ~near_r1).sum(), (ghost & band).sum())
        cnt.add("keep" + sfx, (real & band & near_r1).sum(), (real & band).sum())
    glass = l1 == GLASS
    cnt.add("keep_glass", (glass & near_r1).sum(), glass.sum())
    rec = ghost & (clean > 0)
    cnt.add("recovery", (rec & (out > 0) & (np.abs(out - clean) <= tol(clean))).sum(), rec.sum())
    empty = clean == 0
    cnt.add("hallucination", (empty & (out > 0) & ~near_r1).sum(), empty.sum())


def chamfer_f1(a, b, thr=0.10):
    from scipy.spatial import cKDTree
    if len(a) == 0 or len(b) == 0:
        return None
    da, _ = cKDTree(b).query(a, workers=4)
    db, _ = cKDTree(a).query(b, workers=4)
    p, r = (da < thr).mean(), (db < thr).mean()
    return 0.5 * (da.mean() + db.mean()), (2 * p * r / (p + r) if p + r else 0.0)


def to_xyz(depth, rays):
    m = depth > 0
    return (depth[None] * rays)[:, m].T


class FlowMethod:
    def __init__(self, ckpt, steps, device, bf16=True):
        self.model, self.lu, self.cfg = setup_model(ckpt, device=device)
        self.steps, self.device, self.bf16 = steps, device, bf16

    @torch.no_grad()
    def __call__(self, cond_depth, ids):
        cfg = self.cfg
        cond = flow.encode(self.lu, cond_depth, None, cfg.data.data_format, False)
        noise = torch.stack([torch.randn((1, *cond.shape[2:]), device=self.device,
                                         generator=torch.Generator(device=self.device).manual_seed(NOISE_SEED + i))
                             for i in ids])
        x = cond[:, :1] + cfg.flow.bridge_sigma * noise if cfg.flow.source == "bridge" else noise

        def velocity(t, x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                return self.model(t, x, cond=cond).float()

        x = flow.euler_trajectory(velocity, x, num_steps=self.steps)[-1]
        return flow.decode(self.lu, x, cfg.data.data_format, False)[0][:, 0]


class SegMethod:
    def __init__(self, path, dataset, shape, device):
        self.model, self.pre, _ = load_model(Path(path), device)
        self.rays = unit_rays(dataset, *shape, device)

    @torch.no_grad()
    def predict(self, cond_depth):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return seg_forward(self.model, make_input(cond_depth, self.pre, self.rays)).float().argmax(1)

    def __call__(self, cond_depth, ids):
        return apply_classes(self.predict(cond_depth), cond_depth)


class TwoStageMethod:
    """Stage 1 flags ghosts (a classifier, or the labels for an upper bound); stage 2 fills
    each flagged pixel from the flow model's output, if that output left the ghost depth
    (else the pixel stays deleted). near=True only accepts fills in front of the ghost: the
    reflector (mirror, glass) lies between the sensor and the virtual point it creates.
    Unflagged pixels keep the classifier's output (r1, or r2 where it picked r2)."""

    def __init__(self, mask, flow_method, near, dataset, shape, device):
        self.seg = None if mask == "oracle" else SegMethod(mask, dataset, shape, device)
        self.flow, self.near = flow_method, near
        self.needs_meta = self.seg is None

    @torch.no_grad()
    def __call__(self, cond_depth, ids, metas=None):
        r1 = cond_depth[:, 0]
        if self.seg is None:
            lab = torch.from_numpy(np.stack([m["lab1"] for m in metas])).to(r1.device)
            base = torch.where(lab == GHOST, torch.zeros_like(r1), r1)
            flagged = (lab == GHOST) & (r1 > 0)
        else:
            pred = self.seg.predict(cond_depth)
            base = apply_classes(pred, cond_depth)
            flagged = (pred == (2 if cond_depth.shape[1] == 1 else 3)) & (r1 > 0)  # ghost / drop
        fill = self.flow(cond_depth, ids).float()
        ok = (fill > 0) & ((fill - r1).abs() > tol(r1))
        if self.near:
            ok &= fill < r1
        return torch.where(flagged & ok, fill, base)


def apply_classes(pred, cond_depth):
    """Classifier prediction -> output range image (deleting ghosts, or taking r2)."""
    r1 = cond_depth[:, 0]
    out = torch.where(pred == 1, r1, torch.zeros_like(r1))
    if cond_depth.shape[1] > 1:
        out = torch.where(pred == 2, cond_depth[:, 1], out)
    return out * (r1 > 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="tools/ghost_pairs.py --out")
    p.add_argument("--arm", choices=("strong", "dual"), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", required=True, help="name=spec or identity / oracle")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--every", type=int, default=10, help="3D metrics on every n-th frame")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--figures", type=int, default=6)
    p.add_argument("--fig-tag", default="", help="suffix for the figure dir (keeps earlier figures)")
    args = p.parse_args()

    device = torch.device("cuda")
    pairs = args.root / args.arm
    frames = [f for f in json.loads((pairs / "frames.json").read_text()) if f["split"] == args.split]
    if args.limit:
        frames = frames[:: max(1, len(frames) // args.limit)][: args.limit]
    shape = np.load(pairs / frames[0]["file_name"])["depth_pr"].shape[-2:]
    rays = unit_rays(args.dataset, *shape, "cpu").numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_ids = set(np.linspace(0, len(frames) - 1, args.figures).astype(int).tolist()) if args.figures else set()
    report = {"root": str(args.root), "arm": args.arm, "split": args.split, "frames": len(frames), "methods": {}}
    figs = {}

    for spec in args.methods:
        name, _, rest = spec.partition("=")
        rest = rest or name
        if rest == "identity" or rest == "oracle":
            method = rest
        elif rest.startswith("seg:"):
            method = SegMethod(rest[4:], args.dataset, shape, device)
        elif rest.startswith("twostage:"):  # twostage:<seg .pth | oracle>:<flow ckpt>:<steps>[:near]
            parts = rest.split(":")[1:]
            near = parts[-1] == "near"
            mask, ckpt, steps = parts[:3]
            method = TwoStageMethod(mask, FlowMethod(ckpt, int(steps), device), near, args.dataset, shape, device)
        elif rest.startswith("flow:"):
            ckpt, steps = rest[5:].rsplit(":", 1)
            method = FlowMethod(ckpt, int(steps), device)
        else:
            raise SystemExit(f"unknown method {spec}")
        cnt, c3d = Counter(), []
        for s in range(0, len(frames), args.batch_size):
            batch = frames[s:s + args.batch_size]
            metas = [np.load(args.root / "meta" / f["file_name"]) for f in batch]
            metas = [{k: m[k] for k in ("r1", "r2", "clean", "lab1")} for m in metas]
            if method == "identity":
                outs = [m["r1"] for m in metas]
            elif method == "oracle":
                outs = [m["clean"] for m in metas]
            else:
                cond = torch.from_numpy(np.stack([np.load(pairs / f["file_name"])["depth_pr"] for f in batch])
                                        .astype(np.float32)).to(device)
                ids = [f["sim_sample_id"] for f in batch]
                o = method(cond, ids, metas) if getattr(method, "needs_meta", False) else method(cond, ids)
                outs = list(o.float().cpu().numpy())
            for k, (f, m, o) in enumerate(zip(batch, metas, outs)):
                i = s + k
                o = np.where(np.isfinite(o), o, 0).astype(np.float32)
                score(o, m, cnt)
                both = (o > 0) & (m["clean"] > 0)
                if both.any():
                    c3d.append(("absrel", float(np.median(np.abs(o[both] - m["clean"][both]) / m["clean"][both]))))
                if i % args.every == 0:
                    r = chamfer_f1(to_xyz(o, rays), to_xyz(m["clean"], rays))
                    if r:
                        c3d.append(("chamfer", r[0]))
                        c3d.append(("f1", r[1]))
                if i in fig_ids:
                    figs.setdefault(i, {"r1": m["r1"], "clean": m["clean"], "lab1": m["lab1"]})[name] = o
        res = cnt.result()
        for key in ("absrel", "chamfer", "f1"):
            vals = [v for k, v in c3d if k == key]
            res[key] = float(np.mean(vals)) if vals else None
        report["methods"][name] = {"spec": rest, **res}
        fmt = {k: ("  -  " if v is None else f"{v:.3f}") for k, v in res.items()}
        print(f"{name}: removal {fmt['removal']} keep {fmt['keep']} "
              f"recovery {fmt['recovery']} halluc {fmt['hallucination']} chamfer {fmt['chamfer']} "
              f"f1 {fmt['f1']}", flush=True)
        del method
        torch.cuda.empty_cache()

    out_json = args.out / f"{args.arm}.json"
    if out_json.exists():  # add to the methods of an earlier run rather than replace them
        old = json.loads(out_json.read_text())
        if old.get("frames") == report["frames"]:
            report["methods"] = {**old["methods"], **report["methods"]}
    out_json.write_text(json.dumps(report, indent=1))
    fig_dir = args.out / (f"figures_{args.arm}" + (f"_{args.fig_tag}" if args.fig_tag else ""))
    save_figures(figs, fig_dir, [s.partition("=")[0] for s in args.methods])


def save_figures(figs, out: Path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for i, d in figs.items():
        panels = ["r1", "lab1", "clean"] + [n for n in names if n in d]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 4))
        vmax = float(np.percentile(d["r1"][d["r1"] > 0], 95)) if (d["r1"] > 0).any() else 10
        for ax, k in zip(axes, panels):
            if k == "lab1":
                ax.imshow(d[k], cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
                ax.set_title("r1 label (red = ghost)")
            else:
                ax.imshow(np.where(d[k] > 0, d[k], np.nan), cmap="turbo", vmin=0, vmax=vmax, interpolation="nearest")
                ax.set_title(k)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"frame_{i:05d}.png", dpi=80)
        plt.close(fig)


if __name__ == "__main__":
    main()
