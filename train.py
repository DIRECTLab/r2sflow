import dataclasses
import datetime
import json
import os
import warnings
from pathlib import Path

import accelerate
import datasets as ds
import einops
import matplotlib.cm as cm
import torch
import torch.nn.functional as F
import torchcfm
import torchdiffeq
from ema_pytorch import EMA
from rich import print
from simple_parsing import ArgumentParser
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import r2flow.models
import r2flow.utils
import r2flow.utils.artifacts
import r2flow.utils.temporal

warnings.filterwarnings("ignore", category=UserWarning)


def main(cfg: r2flow.utils.option.DefaultConfig):
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.suppress_errors = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    # =================================================================================
    # Finetuning (optional, reflow/distillation)
    # =================================================================================

    is_finetuning = cfg.finetuning.init_ckpt is not None
    # Train on saved couplings (sample_dir). With init_ckpt this is reflow/distillation
    # of that model; without it, a fresh model built from cfg.model learns the couplings:
    # knowledge distillation into a different (e.g. smaller) student.
    from_samples = cfg.finetuning.sample_dir is not None
    is_student = from_samples and not is_finetuning
    is_conditional = cfg.model.cond_channels > 0
    assert not (
        is_finetuning and cfg.finetuning.init_weights is not None
    ), "init_ckpt (reflow) and init_weights (1-RF from pretrained) are exclusive"
    if is_finetuning:
        assert Path(cfg.finetuning.init_ckpt).exists()
        assert cfg.finetuning.sample_dir is not None
        model, lidar_utils, last_cfg = r2flow.utils.inference.setup_model(
            cfg.finetuning.init_ckpt
        )
        # Conditional reflow (tools/make_reflow_data.py): the teacher fixes the
        # condition channels and where x_0 comes from.
        is_conditional = getattr(model, "cond_channels", 0) > 0
        cfg.model.cond_channels = last_cfg.model.cond_channels
        cfg.flow.source = last_cfg.flow.source
        cfg.flow.bridge_sigma = last_cfg.flow.bridge_sigma
        if cfg.finetuning.k_distil is not None:
            cfg.flow.num_sampling_steps = cfg.finetuning.k_distil
        r2flow.utils.training.show_diff(last_cfg, cfg)
    elif not is_student:
        assert cfg.finetuning.k_distil is None, "k_distil should be None when 1-RF"
    artifact_cfg = r2flow.utils.artifacts.get_config(cfg.training.cond_artifacts)
    if artifact_cfg is not None:
        assert is_conditional, "cond_artifacts needs a conditional model"
        assert not from_samples, "reflow data already holds the (corrupted) conditions"
        artifact_cfg.min_depth, artifact_cfg.max_depth = cfg.data.min_depth, cfg.data.max_depth

    # =================================================================================
    # Accelerator
    # =================================================================================

    project_dir = Path(cfg.training.output_dir) / cfg.data.dataset / cfg.data.projection

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        mixed_precision=cfg.training.mixed_precision,
        log_with=["tensorboard"],
        project_dir=project_dir,
        dynamo_backend=cfg.training.dynamo_backend,
        dataloader_config=accelerate.DataLoaderConfiguration(
            split_batches=True,
        ),
        step_scheduler_with_optimizer=True,
    )
    if accelerator.is_main_process:
        print(cfg)
        print(f"Number of processes (GPUs): {accelerator.num_processes}")
        os.makedirs(project_dir, exist_ok=True)
        project_name = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        accelerator.init_trackers(project_name=project_name)
        tracker = accelerator.get_tracker("tensorboard")
        path = Path(tracker.logging_dir) / "training_config.json"
        json.dump(dataclasses.asdict(cfg), open(path, "w"), indent=4)
    device = accelerator.device
    accelerate.utils.set_seed(cfg.training.seed, device_specific=True)

    num_steps_training = cfg.training.num_images_training // cfg.training.batch_size
    num_steps_lr_warmup = cfg.training.num_images_lr_warmup // cfg.training.batch_size

    # =================================================================================
    # Models
    # =================================================================================

    channels = [
        3 if cfg.data.data_format == "cartesian" else 1,
        1 if cfg.data.train_reflectance else 0,
    ]

    if not is_finetuning:
        if cfg.model.architecture == "efficient_unet":
            # Efficient U-Net [Saharia et al. NeurIPS 2022]
            # customized in R2DM [Nakashima et al. ICRA 2024]
            model = r2flow.models.EfficientUNet(
                in_channels=sum(channels),
                resolution=cfg.data.resolution,
                base_channels=cfg.model.base_channels,
                temb_channels=cfg.model.temb_channels,
                channel_multiplier=cfg.model.channel_multiplier,
                num_residual_blocks=cfg.model.num_residual_blocks,
                gn_num_groups=cfg.model.gn_num_groups,
                gn_eps=cfg.model.gn_eps,
                attn_num_heads=cfg.model.attn_num_heads,
                coords_encoding=cfg.model.coords_encoding,
                ring=True,
            )
        elif cfg.model.architecture == "adm_unet":
            # ADM U-Net [Dhariwal et al. NeurIPS 2021]
            model = r2flow.models.ADMUNet(
                in_channels=sum(channels),
                resolution=cfg.data.resolution,
                base_channels=cfg.model.base_channels,
                temb_channels=cfg.model.temb_channels,
                channel_multiplier=cfg.model.channel_multiplier,
                num_residual_blocks=cfg.model.num_residual_blocks,
                gn_num_groups=cfg.model.gn_num_groups,
                gn_eps=cfg.model.gn_eps,
                attn_num_heads=cfg.model.attn_num_heads,
                coords_encoding=cfg.model.coords_encoding,
                ring=True,
            )
        elif cfg.model.architecture == "nat_hdit":
            # HDiT [Crowson et al. ICML 2024]
            # customized in R2Flow [Nakashima et al. ICRA 2025]
            model = r2flow.models.HDiT(
                in_channels=sum(channels),
                resolution=cfg.data.resolution,
                base_channels=cfg.model.base_channels,
                time_embed_channels=cfg.model.temb_channels,
                depths=cfg.model.num_residual_blocks,
                num_heads=cfg.model.attn_num_heads,
                patch_size=cfg.model.patch_size,
                dilation=(1, 1, 1, 1),
                positional_embedding=cfg.model.coords_encoding,
                ring=True,
                cond_channels=cfg.model.cond_channels,
            )
        else:
            raise ValueError(f"Unknown: {cfg.model.architecture}")
        assert not is_conditional or cfg.model.architecture == "nat_hdit", (
            "cond_channels is implemented for HDiT only"
        )

        if cfg.finetuning.init_weights is not None:
            # Before model.coords and the EMA copy, so both start from these weights
            assert cfg.model.architecture == "nat_hdit", "init_weights supports HDiT"
            r2flow.utils.training.load_pretrained_weights(
                model,
                cfg.finetuning.init_weights,
                channel_index=list(range(sum(channels))),
                cfg=cfg,
            )

    if "spherical" in cfg.data.projection:
        # Spherical projection
        ray_angles = r2flow.utils.lidar.SPHERICAL_RAY_ANGLES[cfg.data.dataset]
        model.coords = ray_angles(*cfg.data.resolution)
    elif "unfolding" in cfg.data.projection:
        # Scan unfolding
        model.coords = F.interpolate(
            torch.load(f"r2flow/data/{cfg.data.dataset}/unfolding_angles.pth"),
            size=cfg.data.resolution,
            mode="nearest-exact",
        )
    else:
        raise ValueError(f"Unknown: {cfg.data.projection}")

    if accelerator.is_main_process:
        print(
            f"Number of model parameters: {r2flow.utils.inference.count_parameters(model):,}"
        )

    if accelerator.is_main_process:
        ema = EMA(
            model,
            beta=cfg.training.ema_decay,
            update_every=cfg.training.ema_update_every,
            update_after_step=num_steps_lr_warmup
            * cfg.training.gradient_accumulation_steps,
        )
        ema.to(device)

    if not is_finetuning:
        lidar_utils = r2flow.utils.lidar.LiDARUtility(
            resolution=cfg.data.resolution,
            format=cfg.data.data_format,
            min_depth=cfg.data.min_depth,
            max_depth=cfg.data.max_depth,
            ray_angles=model.coords,
        )
        lidar_utils.to(device)

    # =================================================================================
    # Flow matching
    # =================================================================================

    if cfg.flow.formulation == "icfm":
        # This is equivalent to 1-rectified flow if sigma is 0
        fm = torchcfm.conditional_flow_matching.ConditionalFlowMatcher(
            sigma=cfg.flow.sigma
        )
    elif cfg.flow.formulation == "otcfm":
        # No improvement was observed with OT couplings, which may be due to a small batch size.
        fm = torchcfm.conditional_flow_matching.ExactOptimalTransportConditionalFlowMatcher(
            sigma=cfg.flow.sigma
        )
    else:
        raise ValueError(f"Unknown: {cfg.flow.formulation}")

    timestep_sampler = r2flow.utils.timestep_sampler.TimestepSampler(
        distribution=cfg.training.timestep_distribution,
        k_distill=cfg.finetuning.k_distil,
    )

    if cfg.training.loss_fn == "l2":
        # Rectified Flow [Liu et al. ICLR 2023]
        loss_fn = F.mse_loss
    elif cfg.training.loss_fn == "l1":
        loss_fn = F.l1_loss
    elif cfg.training.loss_fn == "smooth_l1":
        loss_fn = F.smooth_l1_loss
    elif cfg.training.loss_fn == "pseudo_huber":
        # 2-Rectifed Flow++ [Lee et al. NeurIPS 2024]
        loss_fn = r2flow.utils.training.pseudo_huber_loss
    else:
        raise ValueError(f"Unknown: {cfg.training.loss_fn}")

    # =================================================================================
    # Optimizer & dataloader
    # =================================================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        betas=(cfg.training.adam_beta1, cfg.training.adam_beta2),
        weight_decay=cfg.training.adam_weight_decay,
        eps=cfg.training.adam_epsilon,
    )

    if from_samples:
        dataset = r2flow.utils.training.IndexedSamples(
            sample_dir=cfg.finetuning.sample_dir,
        )
    elif cfg.data.dataset in ("go2w_pseudoreal", "ghostfwl", "3dref_ouster", "3dref_hesai"):
        assert is_conditional, "go2w_pseudoreal pairs train a conditional model"
        assert cfg.data.data_dir is not None, "--data_dir <pair dir> is required"
        if cfg.training.temporal:
            # Temporal consistency study (r2flow/utils/temporal.py): dense-grid pairs
            # with tools/make_temporal_index.py poses.
            mode = {"prevcond": "prevcond", "loss": "pair"}[cfg.training.temporal]
            if mode == "prevcond":
                assert cfg.model.cond_channels == 2, "prevcond: input + previous output (--cond_channels 2)"
            dataset = r2flow.utils.training.TemporalPairs(
                cfg.data.data_dir, split="train", mode=mode,
                teacher_dir=cfg.training.temporal_teacher_dir,
            )
        else:
            dataset = r2flow.utils.training.PairedScans(cfg.data.data_dir, split="train")
    else:
        assert not is_conditional, f"{cfg.data.dataset} has no condition images"
        extra = {} if cfg.data.data_dir is None else {"data_dir": cfg.data.data_dir}
        dataset = ds.load_dataset(
            path=f"r2flow/data/{cfg.data.dataset}",
            name=cfg.data.projection,
            split=ds.Split.TRAIN,
            num_proc=cfg.training.num_workers,
            trust_remote_code=True,
            **extra,
        ).with_format("torch")

    if accelerator.is_main_process:
        print(dataset)

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        drop_last=True,
        pin_memory=True,
    )

    lr_scheduler = r2flow.utils.training.get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_steps_lr_warmup * cfg.training.gradient_accumulation_steps,
        num_training_steps=num_steps_training
        * cfg.training.gradient_accumulation_steps,
    )

    model, lidar_utils, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, lidar_utils, optimizer, dataloader, lr_scheduler
    )

    # =================================================================================
    # Utilities
    # =================================================================================

    def preprocess(batch, depth_key: str = "depth"):
        x = []
        if cfg.data.data_format == "cartesian":
            assert depth_key == "depth", "conditioning supports range formats only"
            mask = lidar_utils.get_mask(batch["depth"])
            x += [batch["xyz"] / lidar_utils.max_depth * mask]
        else:
            x += [lidar_utils.convert_metric_depth(batch[depth_key].to(device))]
        if cfg.data.train_reflectance:
            assert depth_key == "depth", "conditioning supports depth-only models"
            x += [lidar_utils.normalize(batch["reflectance"].to(device))]
        x = torch.cat(x, dim=1)
        x = F.interpolate(x.to(device), size=cfg.data.resolution, mode="nearest-exact")
        return x

    def temporal_consistency_loss(x1_hat, batch, num_cur):
        """L1 between the current and the warped previous clean-image estimates.

        x1_hat: (2B, 1, H, W) normalised estimates x_t + (1 - t) v, current frames
        first. Only pixels where the ground truth itself is consistent count:
        both targets have a return there and the warped previous target agrees
        with the current one (5% + 5 cm), so true disocclusions are not penalised.
        """
        T = batch["T_prev"].to(device)
        kw = dict(min_depth=cfg.data.min_depth, max_depth=cfg.data.max_depth)
        gt_cur = batch["depth"].to(device)
        gt_prev = batch["prev_depth_target"].to(device)
        cur, prev = x1_hat[:num_cur].clamp(-1, 1), x1_hat[num_cur:]
        d_prev = r2flow.utils.temporal.to_metric(prev, **kw) * (gt_prev > 0)
        w = r2flow.utils.temporal.warp_depth(d_prev, T, **kw)
        with torch.no_grad():
            wg = r2flow.utils.temporal.fill_holes(r2flow.utils.temporal.warp_depth(gt_prev, T, **kw))
            agree = (wg > 0) & (gt_cur > 0) & ((wg - gt_cur).abs() < 0.05 * gt_cur + 0.05)
        mask = agree & (w > 0)
        if not mask.any():
            return x1_hat.sum() * 0
        return (r2flow.utils.temporal.to_norm(w, **kw) - cur).abs()[mask].mean()

    def split_channels(image: torch.Tensor):
        range_image, rflct_image = torch.split(image, channels, dim=1)
        return range_image, rflct_image

    @torch.inference_mode()
    def log_images(image, tag: str = "name", global_step: int = 0):
        out = dict()
        range_image, rflct_image = split_channels(image)
        metric_depth = lidar_utils.restore_metric_depth(range_image)
        out[f"{tag}/depth"] = r2flow.utils.render.colorize(
            metric_depth / lidar_utils.max_depth
        )

        if cfg.data.data_format == "cartesian":
            xyz = range_image
        else:
            xyz = lidar_utils.convert_metric_depth(metric_depth, format="cartesian")
            xyz = xyz / lidar_utils.max_depth
        normal = -r2flow.utils.render.estimate_surface_normal(xyz)
        normal = lidar_utils.denormalize(normal)
        bev = r2flow.utils.render.render_point_clouds(
            points=einops.rearrange(xyz, "B C H W -> B (H W) C"),
            colors=einops.rearrange(normal, "B C H W -> B (H W) C"),
            t=torch.tensor([0, 0, 1.0]).to(xyz),
        )
        out[f"{tag}/bev"] = bev.mul(255).clamp(0, 255).byte()

        if rflct_image.numel() > 0:
            rflct_image = lidar_utils.denormalize(rflct_image)
            out[f"{tag}/rflct"] = r2flow.utils.render.colorize(rflct_image, cm.plasma)

        mask = lidar_utils.get_mask(metric_depth)
        out[f"{tag}/mask"] = r2flow.utils.render.colorize(mask, cm.binary_r)

        tracker.log_images(out, step=global_step)

    def sync(fn, *args, **kwargs):
        # This is for computing OT over all processes
        total_rank = accelerator.num_processes
        rank = accelerator.process_index
        args, kwargs = accelerator.gather((args, kwargs))
        outputs = fn(*args, **kwargs)
        outputs = accelerate.utils.broadcast(outputs)
        return [o.chunk(total_rank)[rank] for o in outputs]

    # =================================================================================
    # Sampling
    # =================================================================================

    val_cond = None  # conditional: a fixed batch of condition images for logging

    def ema_velocity(t, x):
        if val_cond is None:
            return ema.ema_model(t, x)
        return ema.ema_model(t, x, cond=val_cond)

    ode_kwargs = dict(
        y0=torch.randn(
            cfg.training.batch_size // accelerator.num_processes,
            sum(channels),
            *cfg.data.resolution,
            device=device,
        ),
        t=torch.linspace(0, 1, cfg.flow.num_sampling_steps + 1, device=device),
        method="dopri5",
        atol=1e-5,
        rtol=1e-5,
    )

    # =================================================================================
    # Main loop
    # =================================================================================

    progress_bar = tqdm(
        range(num_steps_training),
        desc="training",
        dynamic_ncols=True,
        disable=not accelerator.is_main_process,
    )

    global_step = 0
    while global_step < num_steps_training:
        model.train()
        for batch in dataloader:
            # =================================================================================
            # Training
            # =================================================================================

            cond = None
            if from_samples:
                x_1 = preprocess(batch[1])
                x_0 = r2flow.utils.training.restore_x_0(batch[0], x_1.shape[1:], device)
                if is_conditional:
                    # Same coupling the teacher integrated (tools/make_reflow_data.py).
                    cond = preprocess(batch[1], depth_key="cond_depth")
                    if cfg.flow.source == "bridge":
                        x_0 = cond[:, :1] + cfg.flow.bridge_sigma * x_0
            else:
                x_1 = preprocess(batch)
                if is_conditional:
                    if artifact_cfg is not None:
                        batch["cond_depth"], _ = r2flow.utils.artifacts.inject(
                            batch["cond_depth"], artifact_cfg
                        )
                    cond = preprocess(batch, depth_key="cond_depth")
                if cfg.training.temporal == "prevcond":
                    cond = torch.cat([cond, preprocess(batch, depth_key="prev_depth")], dim=1)
                elif cfg.training.temporal == "loss":
                    # The previous frames ride along as extra samples (same noise and t).
                    if artifact_cfg is not None:
                        batch["prev_cond_depth"], _ = r2flow.utils.artifacts.inject(
                            batch["prev_cond_depth"], artifact_cfg
                        )
                    num_cur = x_1.shape[0]
                    x_1 = torch.cat([x_1, preprocess(batch, depth_key="prev_depth_target")])
                    cond = torch.cat([cond, preprocess(batch, depth_key="prev_cond_depth")])
                if cfg.training.augment:
                    if cond is None:
                        (x_1,) = r2flow.utils.training.augment_azimuth(x_1)
                    else:
                        x_1, cond = r2flow.utils.training.augment_azimuth(x_1, cond)
                if is_conditional and cfg.flow.source == "bridge":
                    x_0 = cond[:, :1] + cfg.flow.bridge_sigma * torch.randn_like(cond[:, :1])
                else:
                    x_0 = torch.randn_like(x_1)

            temporal_loss = cfg.training.temporal == "loss" and not from_samples
            t_sample = timestep_sampler(x_1.shape[0], device=device)
            if temporal_loss:
                # Shared noise and t per (current, previous) pair: the noise is fixed
                # per pixel across frames, as with fixed-noise inference.
                assert cfg.flow.source == "noise", "temporal loss assumes the noise source"
                x_0 = torch.cat([x_0[:num_cur], x_0[:num_cur]])
                t_sample = torch.cat([t_sample[:num_cur], t_sample[:num_cur]])
            t, x_t, u_t = sync(
                fm.sample_location_and_conditional_flow,
                x0=x_0,
                x1=x_1,
                t=t_sample,
            )

            with accelerator.accumulate(model):
                v_t = model(t=t, x=x_t) if cond is None else model(t=t, x=x_t, cond=cond)
                loss = loss_fn(v_t, u_t)
                if temporal_loss:
                    loss_flow = loss
                    loss_temp = temporal_consistency_loss(
                        x_t.float() + (1 - t.float()).view(-1, 1, 1, 1) * v_t.float(), batch, num_cur
                    )
                    loss = loss_flow + cfg.training.temporal_weight * loss_temp
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # =================================================================================
            # Logging
            # =================================================================================

            global_step += 1
            num_images = global_step * cfg.training.batch_size
            log = {f"training/loss/{cfg.training.loss_fn}": loss.item()}
            if temporal_loss:
                log["training/loss/flow"] = loss_flow.item()
                log["training/loss/temporal"] = loss_temp.item()
            for j, group in enumerate(optimizer.param_groups):
                log[f"training/lr/{j}"] = group["lr"]

            if accelerator.is_main_process:
                ema.update()
                log["training/ema/decay"] = ema.get_current_decay()

                if global_step == 1:
                    log_images(x_1, "dataset", num_images)
                    if cond is not None:
                        n_val = ode_kwargs["y0"].shape[0]
                        val_cond = cond[:n_val].detach().clone()
                        log_images(val_cond[:, :1], "condition", num_images)  # input channel only
                        if cfg.flow.source == "bridge":
                            ode_kwargs["y0"] = val_cond[:, :1] + cfg.flow.bridge_sigma * torch.randn_like(val_cond[:, :1])

                if global_step % cfg.training.num_steps_logging == 0:
                    ema.ema_model.nfe = 0
                    with torch.no_grad():
                        x_1_ = torchdiffeq.odeint(func=ema_velocity, **ode_kwargs)[-1]
                    log["validation/nfe"] = ema.ema_model.nfe
                    log_images(x_1_, "sample", num_images)

                if global_step % cfg.training.num_steps_checkpoint == 0 or global_step >= num_steps_training:
                    save_dir = Path(tracker.logging_dir) / "models"
                    save_dir.mkdir(exist_ok=True, parents=True)
                    torch.save(
                        {
                            "cfg": dataclasses.asdict(cfg),
                            "weights": ema.ema_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "num_images": num_images,
                        },
                        save_dir / f"checkpoint_{num_images:010d}.pth",
                    )

            accelerator.log(log, step=num_images)
            progress_bar.update(1)
            if global_step >= num_steps_training:
                break

    accelerator.end_training()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_arguments(r2flow.utils.option.DefaultConfig, dest="cfg")
    main(parser.parse_args().cfg)
