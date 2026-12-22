#!/usr/bin/env python3
"""Size, speed and memory of trained real->sim checkpoints, one forward pass (= one step).

batch 1 is what the live node runs; on a big GPU it is launch-bound, so batch 16
(per sample) is also reported as a proxy for a compute-bound device such as a
Jetson. Peak memory is torch's allocator peak for a batch-1 bf16 pass, weights
included.

    python tools/bench_models.py teacher=<ckpt> small=<ckpt> ... > table.md

A RangeNet segmenter (tools/train_seg.py) is benchmarked with
name=rangenet:<backbone 21|53>:<H>x<W> (5 input channels, 3 classes).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from r2flow.utils.inference import setup_model  # noqa: E402


def timed(model, batch, device, iters):
    x = torch.randn(batch, 1, *model.resolution, device=device)
    cond = torch.randn(batch, max(getattr(model, "cond_channels", 1), 1), *model.resolution, device=device)
    t = torch.zeros(batch, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            model(t, x, cond=cond)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            model(t, x, cond=cond)
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000 / batch


class _Seg(torch.nn.Module):
    """A RangeNet behind the flow models' (t, x, cond) call signature."""

    def __init__(self, backbone: int, resolution):
        super().__init__()
        from r2flow.metrics.models import rangenet as rn

        inputs = {"range": True, "xyz": True, "remission": True, "mask": False}
        self.net = rn.RangeNet(inputs=inputs, num_classes=3, backbone=backbone)
        self.resolution = resolution

    def forward(self, t, x, cond=None):
        x = x.expand(-1, 5, -1, -1)
        W, pad = x.shape[-1], (-x.shape[-1]) % 32  # as train_ghost_seg.seg_forward
        if pad:
            x = torch.cat([x, x[..., :pad]], -1)
        return self.net(x.contiguous())[..., :W]


def main() -> None:
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name()}\n")
    print("| model | resolution | base ch | blocks | patch | params (M) | fp16 weights (MB) | peak mem batch 1 (MB) "
          "| batch 1 (ms/step) | batch 16 (ms/sample/step) | vs first |")
    print("|:-|:-|-:|:-|:-|-:|-:|-:|-:|-:|-:|")
    ref = None
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        if path.startswith("rangenet:"):
            _, bb, res = path.split(":")
            model, cfg = _Seg(int(bb), [int(v) for v in res.split("x")]).to(device).eval(), None
        else:
            model, _, cfg = setup_model(path, device=device)
            model.eval()
        params = sum(p.numel() for p in model.parameters())
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        b1 = timed(model, 1, device, 30)
        peak = torch.cuda.max_memory_allocated() / 2**20
        b16 = timed(model, 16, device, 10)
        ref = ref or b16
        res = "x".join(map(str, model.resolution))
        if cfg is None:
            arch = f"RangeNet{path.split(':')[1]} | - | -"
        else:
            m = cfg.model
            arch = f"{m.base_channels} | {'-'.join(map(str, m.num_residual_blocks))} | {'x'.join(map(str, m.patch_size))}"
        print(f"| {name} | {res} | {arch} | {params / 1e6:.1f} | {params * 2 / 2**20:.0f} | {peak:.0f} | "
              f"{b1:.1f} | {b16:.2f} | {ref / b16:.1f}x |", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
