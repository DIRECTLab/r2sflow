import math
import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from rich.console import Console
from rich.table import Table
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_constant_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def pseudo_huber_loss(v_t, u_t, coef=0.00054):
    """
    The coefficient 0.00054 is designed for image domains in [2]
    [1] Improving the Training of Rectified Flows (https://arxiv.org/abs/2405.20320)
    [2] Improved Techniques for Training Consistency Models (https://arxiv.org/abs/2310.14189)
    """
    assert v_t.shape == u_t.shape
    _, C, H, W = v_t.shape
    const = coef * math.sqrt(C * H * W)
    loss = torch.sqrt((v_t - u_t).pow(2) + const**2) - const
    loss = loss.mean()
    return loss


# class SampledCoupling(torch.utils.data.Dataset):
#     def __init__(self, sample_dir):
#         self.sample_dir = Path(sample_dir)
#         self.files = list(sorted(self.sample_dir.glob("*.pth")))

#     def __len__(self):
#         return len(self.files)

#     def __getitem__(self, idx):
#         path = self.files[idx]
#         x_1 = torch.load(path, map_location="cpu")
#         x_0_seed = int(re.search(r"\d{10}", str(path)).group())
#         return x_0_seed, x_1

#     def __repr__(self):
#         return f"#data: {len(self.files):,}"


class IndexedSamples(torch.utils.data.Dataset):
    def __init__(self, sample_dir):
        self.sample_dir = Path(sample_dir)
        self.files = list(sorted(self.sample_dir.glob("*.pth")))
        print(f"Found {len(self.files):,} samples!")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        x_1_dict = torch.load(path, map_location="cpu")
        x_0_seed = int(re.search(r"\d{10}", str(path)).group())
        return x_0_seed, x_1_dict

    def __repr__(self):
        return f"#data: {len(self.files):,}"


class PairedScans(torch.utils.data.Dataset):
    """(pseudo-real, sim) range-image pairs written by tools/make_pseudoreal.py.

    `pair_dir/frames.json` lists one entry per pair; each `.npz` holds metric
    depth images `depth_sim` (target) and `depth_pr` (condition), (1, H, W).
    Pairs from tools/make_render_pairs.py also carry `valid_sim`, returned as `valid`.
    Several pairs share a sim frame when more than one seed was generated.
    """

    def __init__(self, pair_dir, split: str = "train"):
        import json

        self.pair_dir = Path(pair_dir)
        frames = json.loads((self.pair_dir / "frames.json").read_text())
        self.items = [f for f in frames if f["split"] == split]
        if not self.items:
            raise ValueError(f"no {split!r} pairs in {self.pair_dir}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import numpy as np

        item = self.items[idx]
        data = np.load(self.pair_dir / item["file_name"])
        out = {
            "sample_id": item["sim_sample_id"],
            "depth": torch.from_numpy(data["depth_sim"].astype("float32")),
            "cond_depth": torch.from_numpy(data["depth_pr"].astype("float32")),
        }
        if "valid_sim" in data:  # tools/make_render_pairs.py: pixels the target sensor saw
            out["valid"] = torch.from_numpy(data["valid_sim"].astype(bool))
        return out

    def __repr__(self):
        return f"PairedScans({self.pair_dir}, {len(self)} pairs)"


class TemporalPairs(PairedScans):
    """Dense-grid pairs with their previous frame (tools/make_temporal_index.py).

    mode "prevcond" (train.py --temporal prevcond): adds `prev_depth`, the previous
    frame's output warped and hole-filled into this frame, as a second condition
    channel. It is the model's own saved output (tools/make_teacher_outputs.py,
    `teacher_dir`) with probability p_teacher, the previous ground truth with
    p_gt, and empty otherwise (also on an episode's first frame), so the model
    learns to use the hint without depending on it. The transform gets small
    random errors (`pose_noise`: metres, degrees), as live odometry would.

    mode "pair" (train.py --temporal loss): only frames with a previous frame;
    adds that frame's `prev_depth_target` and `prev_cond_depth` (unwarped) and
    `T_prev`, the grid-frame transform previous -> current.
    """

    def __init__(self, pair_dir, split: str = "train", mode: str = "prevcond", teacher_dir=None,
                 p_teacher: float = 0.7, p_gt: float = 0.15, pose_noise=(0.01, 0.3)):
        import json

        import numpy as np

        super().__init__(pair_dir, split)
        frames = json.loads((self.pair_dir / "frames.json").read_text())
        index = {f["file_name"]: i for i, f in enumerate(frames)}
        t = np.load(self.pair_dir / "temporal.npz")
        self.frames, self.pose, self.prev = frames, t["pose"], t["prev"]
        self.rows = [index[f["file_name"]] for f in self.items]
        self.mode = mode
        if mode == "pair":
            keep = [k for k, r in enumerate(self.rows) if self.prev[r] >= 0]
            self.items, self.rows = [self.items[k] for k in keep], [self.rows[k] for k in keep]
        elif mode != "prevcond":
            raise ValueError(f"unknown temporal mode {mode!r}")
        self.teacher_dir = None if teacher_dir is None else Path(teacher_dir)
        if mode == "prevcond" and self.teacher_dir is None:
            raise ValueError("prevcond needs teacher_dir (tools/make_teacher_outputs.py)")
        self.p_teacher, self.p_gt, self.pose_noise = p_teacher, p_gt, pose_noise

    def _transform(self, row: int, noisy: bool):
        import numpy as np

        from r2flow.utils.temporal import grid_transform

        T = grid_transform(self.pose[self.prev[row]], self.pose[row])
        if noisy and self.pose_noise is not None:
            trans, deg = self.pose_noise
            axis = torch.randn(3, dtype=torch.float64).numpy()
            axis /= np.linalg.norm(axis)
            a = np.radians(torch.randn(()).item() * deg)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            jitter = np.eye(4)
            jitter[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
            jitter[:3, 3] = torch.randn(3, dtype=torch.float64).numpy() * trans
            T = jitter @ T
        return torch.from_numpy(T).float()

    def __getitem__(self, idx):
        import numpy as np

        from r2flow.utils.temporal import fill_holes, warp_depth

        out = super().__getitem__(idx)
        row = self.rows[idx]
        j = int(self.prev[row])
        prev_file = self.frames[j]["file_name"] if j >= 0 else None
        if self.mode == "pair":
            data = np.load(self.pair_dir / prev_file)
            out["prev_depth_target"] = torch.from_numpy(data["depth_sim"].astype("float32"))
            out["prev_cond_depth"] = torch.from_numpy(data["depth_pr"].astype("float32"))
            out["T_prev"] = self._transform(row, noisy=False)
            return out
        u = torch.rand(()).item()  # torch RNG: reseeded per DataLoader worker
        prev = None
        if j >= 0 and u < self.p_teacher:
            prev = np.load(self.teacher_dir / (Path(prev_file).stem + ".npy")).astype("float32")
        elif j >= 0 and u < self.p_teacher + self.p_gt:
            prev = np.load(self.pair_dir / prev_file)["depth_sim"].astype("float32")
        if prev is None:
            out["prev_depth"] = torch.zeros_like(out["cond_depth"])
        else:
            w = warp_depth(torch.from_numpy(prev)[None], self._transform(row, noisy=True))
            out["prev_depth"] = fill_holes(w)[0]
        return out

    def __repr__(self):
        return f"TemporalPairs({self.pair_dir}, mode={self.mode}, {len(self)} frames)"


def augment_azimuth(*images: torch.Tensor, generator=None) -> list[torch.Tensor]:
    """Random azimuth roll + horizontal flip, identical for every image.

    Valid for any 360 deg spherical range image: a roll is a yaw of the sensor
    and a flip mirrors the scene, both of which leave the elevation rows intact.
    """
    B, _, _, W = images[0].shape
    device = images[0].device
    shift = torch.randint(0, W, (B,), generator=generator).to(device)
    flip = (torch.rand(B, generator=generator) < 0.5).to(device)
    cols = (torch.arange(W, device=device)[None] - shift[:, None]) % W  # (B, W)
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    out = []
    for img in images:
        index = cols[:, None, None, :].expand(-1, img.shape[1], img.shape[2], -1)
        out.append(torch.gather(img, 3, index))
    return out


def restore_x_0(seeds, shape, device):
    zs = []
    for seed in seeds.cpu().tolist():
        rng = torch.Generator(device=device).manual_seed(seed)
        zs.append(torch.randn(*shape, device=device, generator=rng))
    return torch.stack(zs, dim=0)


def _detect_diff(cfg_1: Any, cfg_2: Any, path: str = "") -> Dict[str, tuple]:
    if type(cfg_1) is not type(cfg_2):
        return {path or "<root>": (cfg_1, cfg_2)}
    if not is_dataclass(cfg_1):
        return {path or "<root>": (cfg_1, cfg_2)} if cfg_1 != cfg_2 else {}

    diffs: Dict[str, tuple] = {}
    for f in fields(cfg_1):
        av, bv = getattr(cfg_1, f.name), getattr(cfg_2, f.name)
        child_path = f"{path}.{f.name}" if path else f.name
        if is_dataclass(av):
            diffs.update(_detect_diff(av, bv, child_path))
        elif av != bv:
            diffs[child_path] = (av, bv)
    return diffs


# Same release as hubconf._get_url
_RELEASE_URL = "https://github.com/kazuto1011/r2flow/releases/download/weights/{}.pth"


def load_pretrained_weights(
    model: torch.nn.Module, source: str, channel_index: List[int], cfg: Any = None
):
    """Load R2Flow weights into a freshly built HDiT, adapting the channel count.

    `source` is a checkpoint path or a release name (e.g. "r2flow-kitti360-1rf").
    Only the tokenizer conv and the detokenizer linear depend on the number of
    image channels; they keep the checkpoint channels in `channel_index` (e.g.
    [0] to keep depth from a depth+reflectance model). Extra tokenizer input
    channels (a conditional model's `cond_channels`) are zero-initialised. The `coords` buffer is
    skipped since the caller sets the target sensor's ray angles. A learnable
    positional table at another token resolution is resized bilinearly (resolution
    study: a 64 x 1024 model initialises a 32 x 512 one). A model with another patch
    size gets the tokenizer kernel resized (nearest, scaled by the patch-area ratio so a
    flat image gives the same response) and the detokenizer's per-sub-pixel rows
    resampled (ghost study: patch 1x4 -> 4x4 at 512 x 416). Any other mismatch raises
    instead of silently loading a partial model.
    """
    from .option import DefaultConfig

    if Path(source).exists():
        ckpt = torch.load(source, map_location="cpu")
    else:
        ckpt = torch.hub.load_state_dict_from_url(
            _RELEASE_URL.format(source), map_location="cpu"
        )
    if cfg is not None:
        try:  # informational only; an older release config may not validate any more
            show_diff(DefaultConfig(**ckpt["cfg"]), cfg)
        except Exception as e:
            print(f"(config diff skipped: {type(e).__name__})")

    src = dict(ckpt["weights"])
    src.pop("coords", None)
    dst = model.state_dict()
    if set(src) != set(dst) - {"coords"}:
        raise ValueError(
            f"key mismatch: missing {sorted(set(dst) - set(src) - {'coords'})}, "
            f"unexpected {sorted(set(src) - set(dst))}"
        )

    dst_patch = tuple(model.patch_size)
    src_patch = tuple(src["tokenizer.0.weight"].shape[2:])  # the kernel is the patch
    num_patch = src_patch[0] * src_patch[1]
    F_ = torch.nn.functional

    def resample_rows(v):  # (P1 * P2 * C, ...) laid out (P1 P2 C) -> destination patch
        if src_patch == dst_patch:
            return v
        rest = v.shape[1:]
        v = v.reshape(src_patch[0], src_patch[1], -1).permute(2, 0, 1)[None].float()
        v = F_.interpolate(v, size=dst_patch, mode="nearest")[0].permute(1, 2, 0)
        return v.reshape(-1, *rest)

    sliced = []
    patch_keys = ("tokenizer.0.weight", "detokenizer.1.weight", "detokenizer.1.bias")
    for key, value in src.items():
        if value.shape == dst[key].shape and not (src_patch != dst_patch and key in patch_keys):
            continue  # (a patch change can leave a layer's shape equal but its layout not)
        if key == "tokenizer.0.weight":  # (D, C, P1, P2): image channels, then cond channels
            src_cond = int(ckpt["cfg"].get("model", {}).get("cond_channels", 0) or 0)
            src_image = value.shape[1] - src_cond
            # Keep the selected image channels and a conditional checkpoint's trained
            # condition channels; only channels new to this model start at zero.
            value = torch.cat([value[:, channel_index], value[:, src_image:]], dim=1)
            extra = dst[key].shape[1] - value.shape[1]
            if extra > 0:
                # Conditioning channels (model.cond_channels) start at zero, so the
                # conditional model is initially exactly the pretrained one.
                value = torch.cat([value, value.new_zeros(value.shape[0], extra, *value.shape[2:])], dim=1)
            if tuple(value.shape[2:]) != dst_patch:
                area = value.shape[2] * value.shape[3] / (dst_patch[0] * dst_patch[1])
                value = (F_.interpolate(value.float(), size=dst_patch, mode="nearest") * area).to(value.dtype)
        elif value.ndim == 4 and key.endswith("embedding") and value.shape[0] == 1 \
                and value.shape[-1] == dst[key].shape[-1]:
            # Learnable positional table (1, h, w, D) over tokens: a model at another
            # resolution starts from the table resized to its token grid.
            value = torch.nn.functional.interpolate(
                value.permute(0, 3, 1, 2).float(), size=tuple(dst[key].shape[1:3]),
                mode="bilinear", align_corners=False).permute(0, 2, 3, 1).to(value.dtype)
        elif key == "detokenizer.1.weight":  # (P1 * P2 * C, D), laid out (P1 P2 C)
            value = value.view(num_patch, -1, value.shape[-1])[:, channel_index]
            value = resample_rows(value.reshape(-1, value.shape[-1])).to(src[key].dtype)
        elif key == "detokenizer.1.bias":  # (P1 * P2 * C,)
            value = value.view(num_patch, -1)[:, channel_index].reshape(-1)
            value = resample_rows(value[:, None])[:, 0].to(src[key].dtype)
        if value.shape != dst[key].shape:
            raise ValueError(
                f"{key}: checkpoint {tuple(src[key].shape)} vs model {tuple(dst[key].shape)}"
            )
        src[key] = value
        sliced.append(key)

    model.load_state_dict(src, strict=False)  # strict apart from the skipped coords
    print(f"Loaded {len(src):,} tensors from {source} (channel-sliced: {sliced or 'none'})")


def show_diff(last_cfg: Any, current_cfg: Any):
    diff = _detect_diff(last_cfg, current_cfg)
    if not diff:
        Console().print("No differences found.")
        return
    table = Table(title="Configuration", show_lines=True)
    table.add_column("Item", style="cyan", no_wrap=True)
    table.add_column("Last", style="magenta")
    table.add_column("Current", style="green")
    for path, (last, current) in diff.items():
        table.add_row(path, repr(last), repr(current))
    Console().print(table)
