#!/usr/bin/env python3
"""Flatten a USD scene into one world-frame triangle mesh, each triangle tagged with its object.

The object of a mesh is the direct child of the stage's default prim that contains it
(e.g. /Root/SM_HospitalBed_02d8). Instance proxies are expanded, so instanced props
are included. Needs pxr, i.e. the lidargen env:

    ~/.conda/envs/lidargen/bin/python tools/export_scene_mesh.py --usd <hospital.usd> \\
        --out logs/seg/hospital_mesh.npz

Output: vertices (V, 3) float32, faces (F, 3) int32, face_object (F,) int32,
objects (O,) str (object names).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--usd", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    stage = Usd.Stage.Open(args.usd)
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    root = stage.GetDefaultPrim()
    depth = len(root.GetPath().pathString.split("/"))  # object = path component right below the root
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    verts, faces, face_obj, objects, index = [], [], [], [], {}
    nv = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or not UsdGeom.Imageable(prim).ComputeVisibility() == "inherited":
            continue
        mesh = UsdGeom.Mesh(prim)
        pts, counts, idx = (mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(),
                            mesh.GetFaceVertexIndicesAttr().Get())
        if not pts or not counts:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)  # row-vector convention
        v = np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]
        counts, idx = np.asarray(counts), np.asarray(idx)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tri = [np.stack([idx[s] * np.ones(c - 2, int), idx[s + 1:s + c - 1], idx[s + 2:s + c]], 1)
               for s, c in zip(starts, counts) if c >= 3]  # triangle fans
        if not tri:
            continue
        name = prim.GetPath().pathString.split("/")[depth]
        oid = index.setdefault(name, len(index))
        if oid == len(objects):
            objects.append(name)
        t = np.concatenate(tri) + nv
        verts.append(v.astype(np.float32)); faces.append(t.astype(np.int32))
        face_obj.append(np.full(len(t), oid, np.int32)); nv += len(v)
    v, f = np.concatenate(verts), np.concatenate(faces)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, vertices=v, faces=f, face_object=np.concatenate(face_obj), objects=np.array(objects))
    print(f"{len(objects)} objects, {len(v)} vertices, {len(f)} triangles; "
          f"bounds {np.round(v.min(0), 1).tolist()} .. {np.round(v.max(0), 1).tolist()} -> {args.out}")


if __name__ == "__main__":
    main()
