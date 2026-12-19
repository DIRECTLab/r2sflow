#!/usr/bin/env python3
"""Ghost-removal pairs from labelled multi-return lidar (Ghost-FWL, 3DRef).

Per pixel of the sensor's native range image, every labelled return is kept with
its class and strength. From those:

    r1, r2   the strongest and second-strongest return (metric range, 0 = none)
    clean    the strongest return that is not a ghost (0 = none): the target
    lab1/2   class of r1 / r2: 0 none, 1 real surface, 2 glass/mirror, 3 ghost

Written per frame:
    <out>/meta/<stem>.npz              r1, r2, clean, lab1, lab2 (+ s1, s2 strengths)
    <out>/<arm>/<stem>.npz             PairedScans format (r2flow/utils/training.py):
                                       depth_pr (C, H, W) = r1 (strong) or r1, r2 (dual),
                                       depth_sim (1, H, W) = clean, valid_sim (1, H, W)
    <out>/<arm>/labels/<stem>.npy      classifier labels, see tools/semantic_classes.py
                                       TASKS ghost (strong: none/keep/ghost) and
                                       ghost2 (dual: ignore/keep r1/keep r2/drop all)
and <out>/<arm>/frames.json (merged by --merge after all shards are done).

Ghost-FWL (HF ryhara/Ghost-FWL, ghost config; annotation_v1 marks the peak bin of
each return: 0 noise, 1 object, 2 glass, 3 ghost). Geometry from the dataset's own
point-cloud code (src/visualize/fwl_lib/pointcloud_wrapper.py, SPD mode 15):
400 columns x 0.1 deg azimuth, 512 rows x 0.05 deg elevation, 0.15 m bins starting
25 bins in, minus 1.20 m. Columns are padded 400 -> 416 so HDiT's patch 4x4 and
three merges divide evenly. Splits: the official train / valid / test groups
(configs/wds/{train,test}.yaml); other groups are left out, as in the paper.

    python tools/ghost_pairs.py ghostfwl --shard 0 --out r2flow/data/ghost/fwl_pairs
    python tools/ghost_pairs.py merge --out r2flow/data/ghost/fwl_pairs
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FWL_CODE = ROOT / "r2flow/data/ghost/Ghost-FWL-code"
NONE, REAL, GLASS, GHOST = 0, 1, 2, 3

# ------------------------------------------------------------------ Ghost-FWL geometry
FWL_W, FWL_H, FWL_BINS = 400, 512, 700
FWL_PAD = 8                      # columns of padding each side: 400 -> 416
FWL_BIN_M = 10e-10 * 299792458 / 2
FWL_BIN0, FWL_OFFSET_M = 25, 1.20


def fwl_range(bin_f: np.ndarray) -> np.ndarray:
    return (bin_f - FWL_BIN0) * FWL_BIN_M - FWL_OFFSET_M


def fwl_angles(height: int = FWL_H, width: int = FWL_W + 2 * FWL_PAD):
    """(elevation, azimuth) in radians per pixel of the padded grid, centred on the optical
    axis (+-12.8 deg x +-20 deg); row 0 is the top of the view, column 0 the left."""
    col = np.arange(width) - FWL_PAD
    az = np.deg2rad((FWL_W / 2 - col) * 0.1)
    el = np.deg2rad((FWL_H / 2 - np.arange(height)) * 0.05)
    return np.meshgrid(el, az, indexing="ij")


def fwl_xyz(depth: np.ndarray) -> np.ndarray:
    """(H, W) range image -> (N, 3) points of its returns (x forward, y left, z up)."""
    el, az = fwl_angles(*depth.shape)
    m = depth > 0
    d, e, a = depth[m], el[m], az[m]
    return np.stack([d * np.cos(a) * np.cos(e), d * np.sin(a) * np.cos(e), d * np.sin(e)], 1)


def fwl_splits() -> dict[str, str]:
    groups = {}
    for f, keys in (("train.yaml", ("train_wds_groups", "valid_wds_groups")), ("test.yaml", ("test_wds_groups",))):
        s = (FWL_CODE / "configs/wds" / f).read_text()
        for k in keys:
            m = re.search(k + r":\n((?:- .*\n)+)", s)
            for line in m.group(1).splitlines():
                groups[line[2:].strip()] = {"train_wds_groups": "train", "valid_wds_groups": "val",
                                            "test_wds_groups": "test"}[k]
    return groups


def fwl_returns(voxel: np.ndarray, ann: np.ndarray):
    """Labelled returns -> per-pixel (r1, r2, clean, lab1, lab2, s1, s2) on the (512, 400) grid."""
    x, y, b = np.nonzero(ann)
    lab = ann[x, y, b].astype(np.int64)
    cls = np.select([lab == 1, lab == 2, lab == 3], [REAL, GLASS, GHOST], NONE)
    # Sub-bin range: intensity centroid over the peak bin and its neighbours.
    bb = np.stack([np.clip(b - 1, 0, FWL_BINS - 1), b, np.clip(b + 1, 0, FWL_BINS - 1)], 1)
    w = voxel[x[:, None], y[:, None], bb].astype(np.float64)
    strength = w[:, 1]
    bin_f = np.where(w.sum(1) > 0, (w * bb).sum(1) / np.maximum(w.sum(1), 1e-9), b)
    rng = fwl_range(bin_f)
    keep = rng > 0
    return per_pixel(y[keep], x[keep], rng[keep], cls[keep], strength[keep], (FWL_H, FWL_W))


def per_pixel(row, col, rng, cls, strength, shape):
    """Rank each pixel's returns by strength; strongest, second, and strongest non-ghost."""
    H, W = shape
    pix = row * W + col
    order = np.lexsort((-strength, pix))            # by pixel, strongest first
    pix, rng, cls, strength = pix[order], rng[order], cls[order], strength[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    rank = np.arange(len(pix)) - np.maximum.accumulate(np.where(first, np.arange(len(pix)), 0))
    out = {k: np.zeros(H * W, np.float32) for k in ("r1", "r2", "clean", "s1", "s2")}
    out.update({k: np.zeros(H * W, np.uint8) for k in ("lab1", "lab2")})
    for r, (rk, lk, sk) in enumerate((("r1", "lab1", "s1"), ("r2", "lab2", "s2"))):
        m = rank == r
        out[rk][pix[m]], out[lk][pix[m]], out[sk][pix[m]] = rng[m], cls[m], strength[m]
    real = cls != GHOST
    rpix = pix[real]
    firstreal = np.r_[True, rpix[1:] != rpix[:-1]]
    out["clean"][rpix[firstreal]] = rng[real][firstreal]
    return {k: v.reshape(H, W) for k, v in out.items()}


def pad_cols(a: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad, pad)]) if pad else a


def classifier_labels(m: dict) -> dict[str, np.ndarray]:
    """strong (TASKS ghost): 0 no return, 1 keep r1, 2 r1 is a ghost.
    dual (TASKS ghost2): 0 no return, 1 keep r1, 2 r1 ghost -> keep r2, 3 r1 ghost, nothing real behind."""
    l1, l2 = m["lab1"], m["lab2"]
    strong = np.where(l1 == NONE, 0, np.where(l1 == GHOST, 2, 1)).astype(np.uint8)
    dual = np.where(l1 == NONE, 0, np.where(l1 != GHOST, 1, np.where((l2 != NONE) & (l2 != GHOST), 2, 3)))
    return {"strong": strong, "dual": dual.astype(np.uint8)}


def write_frame(out: Path, stem: str, m: dict, split: str, info: dict) -> dict:
    np.savez_compressed(out / "meta" / f"{stem}.npz", **m)
    labels = classifier_labels(m)
    valid = (m["r1"] > 0)[None]
    for arm, cond in (("strong", m["r1"][None]), ("dual", np.stack([m["r1"], m["r2"]]))):
        np.savez_compressed(out / arm / f"{stem}.npz", depth_pr=cond.astype(np.float16),
                            depth_sim=m["clean"][None].astype(np.float16), valid_sim=valid)
        np.save(out / arm / "labels" / f"{stem}.npy", labels[arm])
    l1 = m["lab1"]
    return {"file_name": f"{stem}.npz", "split": split, **info,
            "returns": int((l1 > 0).sum()), "ghost_r1": int((l1 == GHOST).sum()),
            "ghost_r1_recoverable": int(((l1 == GHOST) & (m["clean"] > 0)).sum()),
            "ghost_any": int(((l1 == GHOST) | (m["lab2"] == GHOST)).sum())}


def prepare(out: Path):
    for d in ("meta", "strong/labels", "dual/labels", "frames"):
        (out / d).mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ Ghost-FWL shards
def run_ghostfwl(args):
    import blosc2
    from huggingface_hub import hf_hub_download

    out = args.out
    prepare(out)
    done = out / "frames" / f"fwl_{args.shard:06d}.json"
    if done.exists():
        print(f"{done} exists; skipping")
        return
    splits = fwl_splits()
    name = f"ghost/ghost-{args.shard:06d}.tar"
    tmp = Path(args.tmp) / f"shard{args.shard}"
    path = hf_hub_download("ryhara/Ghost-FWL", name, repo_type="dataset", local_dir=tmp)
    frames, skipped = [], 0
    with tarfile.open(path) as tar:
        members = {}
        for mem in tar.getmembers():
            key, ext = mem.name.split(".", 1)
            members.setdefault(key, {})[ext] = mem
        for i, (key, mm) in enumerate(sorted(members.items())):
            if args.limit and i >= args.limit:
                break
            meta = json.loads(tar.extractfile(mm["json"]).read())
            group = f"{meta['scene_id']}/{meta['hist_id']}"
            split = splits.get(group)
            if split is None or "annotation.b2" not in mm:
                skipped += 1
                continue
            try:
                voxel = blosc2.unpack_array2(tar.extractfile(mm["voxel.b2"]).read())
                ann = blosc2.unpack_array2(tar.extractfile(mm["annotation.b2"]).read())
            except Exception as e:  # the dataset lists a few corrupt frames
                print(f"skip {key}: {e}")
                skipped += 1
                continue
            m = fwl_returns(voxel, ann)
            m = {k: pad_cols(v, FWL_PAD) for k, v in m.items()}
            frames.append(write_frame(out, key, m, split, {"group": group, "shard": args.shard}))
    done.write_text(json.dumps(frames))
    if not args.keep:
        os.remove(path)
    print(f"shard {args.shard}: {len(frames)} frames, {skipped} skipped")


# ------------------------------------------------------------------ merge
def run_merge(args):
    out = args.out
    frames = []
    for f in sorted((out / "frames").glob("*.json")):
        frames += json.loads(f.read_text())
    for i, f in enumerate(frames):
        f["sim_sample_id"] = i
    for arm in ("strong", "dual"):
        (out / arm / "frames.json").write_text(json.dumps(frames))
    stats = {"frames": len(frames), "by_split": {}}
    for s in ("train", "val", "test"):
        fs = [f for f in frames if f["split"] == s]
        n = sum(f["returns"] for f in fs)
        stats["by_split"][s] = {
            "frames": len(fs),
            "ghost_share_of_r1": sum(f["ghost_r1"] for f in fs) / max(n, 1),
            "recoverable_share_of_ghost_r1": sum(f["ghost_r1_recoverable"] for f in fs)
            / max(sum(f["ghost_r1"] for f in fs), 1),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ghostfwl")
    g.add_argument("--shard", type=int, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--keep", action="store_true", help="keep the downloaded shard")
    m = sub.add_parser("merge")
    m.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    {"ghostfwl": run_ghostfwl, "merge": run_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
