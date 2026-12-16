#!/usr/bin/env python3
"""Evaluate trained segmenters (tools/train_seg.py) on the held-out sim episodes.

Each model is run on one or more test inputs (dense, inj, r2sim_<name>, see
tools/train_seg.py). Predictions are scored against the ground-truth labels of the
dense grid, over two pixel sets:

    all     every pixel with a ground-truth label: scene understanding over the full
            grid (a pixel where the input has no return counts as a miss, unless --fill)
    input   only pixels where the raw pseudo-real input (inj) has a return: the
            comparison that is fair to a sparse-input model

`<input>+fill` gives each empty pixel the prediction of the nearest pixel with a
return (2D, iterative dilation): a cheap densification for sparse inputs.

The model's task (train_seg.py --task) decides the classes; for the human task the
report adds person precision / recall, overall and per range bin.

    python tools/eval_seg.py --pairs <pair dir> --out logs/seg/<run>/eval \\
        --runs dense=logs/seg/<run>/dense/model.pth:dense,r2sim_b64_s1,inj \\
               sparse=logs/seg/<run>/sparse/model.pth:inj,inj+fill
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from r2flow.metrics.models import rangenet as rn  # noqa: E402
from semantic_classes import IGNORE, TASKS  # noqa: E402
from train_seg import load_input, make_input  # noqa: E402

RANGE_BINS = [(0.0, 5.0), (5.0, 15.0), (15.0, 1e9)]


def load_model(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    a["task"] = ck.get("task", a.get("task", "nav"))
    inputs = {"range": True, "xyz": True, "remission": True, "mask": False}
    model = rn.RangeNet(inputs=inputs, num_classes=len(TASKS[a["task"]]["classes"]), backbone=a["backbone"])
    model.load_state_dict(ck["model"])
    pre = rn.PreProcess()
    pre.load_state_dict(ck["preprocess"]) if ck["preprocess"] else None
    return model.to(device).eval(), pre.to(device), a


def fill_nearest(pred: torch.Tensor, valid: torch.Tensor, num_classes: int, iters: int = 64) -> torch.Tensor:
    """Give empty pixels the label of a nearby valid pixel (3x3 dilation, azimuth wraps)."""
    pred, valid = pred.clone(), valid.clone()
    for _ in range(iters):
        if bool(valid.all()):
            break
        onehot = F.one_hot(pred.clamp(min=0), num_classes).permute(0, 3, 1, 2).float() * valid[:, None]
        padded = F.pad(F.pad(onehot, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
        votes = F.avg_pool2d(padded, 3, stride=1)
        has = votes.sum(1) > 0
        grow = has & ~valid
        pred[grow] = votes.argmax(1)[grow]
        valid = valid | has
    return pred


class Confusion:
    def __init__(self, classes: list[str]):
        self.classes, self.m = classes, {}

    def add(self, key, pred, gt, mask):
        C = len(self.classes)
        m = self.m.setdefault(key, np.zeros((C, C), np.int64))
        p, g = pred[mask].ravel(), gt[mask].ravel()
        m += np.bincount(g * C + p, minlength=C**2).reshape(C, C)

    def scores(self, key):
        C, names = len(self.classes), self.classes
        m = self.m[key][1:, :]  # rows: true classes except ignore; a predicted 0 (no return) is a miss
        tp = np.array([m[c - 1, c] for c in range(1, C)], np.float64)
        fp = np.array([self.m[key][1:, c].sum() - m[c - 1, c] for c in range(1, C)], np.float64)
        fn = m.sum(1) - tp
        present = m.sum(1) > 0
        iou = np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), np.nan)
        prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
        rec = np.where(present, tp / np.maximum(tp + fn, 1), np.nan)

        def per(v):
            return {names[c]: (None if not present[c - 1] else float(v[c - 1])) for c in range(1, C)}

        return {"miou": float(np.nanmean(iou[present])) if present.any() else None,
                "acc": float(tp.sum() / max(m.sum(), 1)), "iou": per(iou), "precision": per(prec),
                "recall": per(rec), "pixels": int(m.sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="name=model.pth:input1,input2,...")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--figures", type=int, default=6)
    p.add_argument("--every", type=int, default=1, help="evaluate every n-th test frame")
    args = p.parse_args()

    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    frames = [f for f in json.loads((args.pairs / "frames.json").read_text()) if f["split"] == "test"][:: args.every]
    fig_ids = set(np.linspace(0, len(frames) - 1, args.figures).astype(int).tolist())
    for spec in args.runs:
        name, rest = spec.split("=", 1)
        path, inputs = rest.split(":")
        model, pre, margs = load_model(Path(path), device)
        task = TASKS[margs["task"]]
        classes, lut, colors = task["classes"], task["lut"], task["colors"]
        report = {"name": name, "model": path, "train_args": margs, "task": margs["task"], "inputs": {}}
        for inp in inputs.split(","):
            kind, fill = inp.removesuffix("+fill"), inp.endswith("+fill")
            conf, figs = Confusion(classes), []
            for s in range(0, len(frames), args.batch_size):
                batch = frames[s:s + args.batch_size]
                depth = torch.from_numpy(np.stack([load_input(args.pairs, f, kind) for f in batch]))[:, None].to(device)
                raw = np.stack([load_input(args.pairs, f, "inj") for f in batch])
                gt = lut[np.stack([np.load(args.pairs / "labels" / (Path(f["file_name"]).stem + ".npy")) for f in batch])]
                gt_depth = np.stack([np.load(args.pairs / f["file_name"])["depth_sim"][0] for f in batch])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(make_input(depth, pre)).float()
                pred = logits.argmax(1)
                valid = depth[:, 0] > 0
                pred = fill_nearest(pred, valid, len(classes)) if fill else torch.where(valid, pred, torch.zeros_like(pred))
                pred = pred.cpu().numpy()
                labelled = gt != IGNORE
                conf.add("all", pred, gt, labelled)
                conf.add("input", pred, gt, labelled & (raw > 0))
                for lo, hi in RANGE_BINS:
                    conf.add(f"all_{lo:g}-{hi:g}m", pred, gt, labelled & (gt_depth >= lo) & (gt_depth < hi))
                for k in range(len(batch)):
                    if s + k in fig_ids:
                        figs.append((batch[k]["file_name"], depth[k, 0].cpu().numpy(), pred[k], gt[k]))
            report["inputs"][inp] = {key: conf.scores(key) for key in conf.m}
            r = report["inputs"][inp]
            print(f"{name} on {inp}: mIoU all {r['all']['miou']:.3f} input {r['input']['miou']:.3f} | "
                  + " ".join(f"{c}={v:.2f}" for c, v in r["all"]["iou"].items() if v is not None)
                  + (f" | person P={r['all']['precision']['person']:.2f} R={r['all']['recall']['person']:.2f}"
                     if r["all"]["recall"].get("person") is not None else ""), flush=True)
            save_figures(args.out / "figures" / f"{name}__{inp.replace('+', '_')}.png", figs, name, inp,
                         classes, colors)
        (args.out / f"{name}.json").write_text(json.dumps(report, indent=1))


def save_figures(path: Path, figs, name: str, inp: str, classes, colors) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not figs:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(len(figs), 3, figsize=(24, 1.6 * len(figs) + 0.6), squeeze=False)
    for i, (fname, depth, pred, gt) in enumerate(figs):
        ax[i, 0].imshow(np.where(depth > 0, np.log1p(depth), np.nan), aspect="auto", cmap="turbo", interpolation="none")
        ax[i, 1].imshow(colors[pred], aspect="auto", interpolation="none")
        ax[i, 2].imshow(colors[gt], aspect="auto", interpolation="none")
        ax[i, 0].set_ylabel(fname.split("_")[0], fontsize=7)
        for a in ax[i]:
            a.set_xticks([]), a.set_yticks([])
    for a, t in zip(ax[0], [f"input: {inp}", f"prediction: {name}", "ground truth"]):
        a.set_title(t, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c] / 255) for c in range(1, len(classes))]
    fig.legend(handles, classes[1:], loc="lower center", ncol=len(classes) - 1, fontsize=8)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
