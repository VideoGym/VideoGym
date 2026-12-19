from __future__ import annotations
from training.execution.checkpoint.optimizer import (
    _initialize_fsdp_adam_state,
    _strict_fsdp1_checkpoint_loading,
)
from training.execution.distributed import (
    _accelerator,
    _barrier,
    _cuda_checkpoint_boundary,
)
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import shutil
from training.configuration.schema import TrainConfig
from training.execution.sampling import epoch_order, learning_rate, rank_slots


def _lora_checkpoint_parameters(module) -> dict:
    return {
        name: param
        for name, param in module.named_parameters()
        if param.requires_grad or ".lora_A." in name or ".lora_B." in name
    }


def _save_lora_checkpoint(
    destination: Path,
    *,
    accelerator,
    core,
    optimizer,
    progress,
    rollout_rng,
) -> None:
    import numpy as np
    from safetensors.torch import save_file
    import torch

    # Collect rollout RNG across all ranks before main-process-only writes.
    rollout_state = rollout_rng.state_dict()
    if accelerator.is_main_process:
        destination.mkdir(parents=True, exist_ok=True)
        lora_tensors = {
            name: param.detach().cpu().contiguous()
            for name, param in _lora_checkpoint_parameters(core).items()
        }
        save_file(lora_tensors, str(destination / "lora_weights.safetensors"))
        torch.save(optimizer.state_dict(), destination / "optimizer.pt")
        torch.save(
            {"progress": progress.state_dict(), "rollout_rng": rollout_state},
            destination / "trainer_state.pt",
        )
        write_json(
            destination / "lora_checkpoint.json",
            {
                "format": "lora-state-v1",
                "world_size": accelerator.num_processes,
                "tensor_count": len(lora_tensors),
            },
        )
    _barrier(accelerator)
    rng_payload = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if accelerator.device.type == "cuda":
        rng_payload["cuda"] = torch.cuda.get_rng_state(accelerator.device)
    torch.save(rng_payload, destination / f"rng_rank_{accelerator.process_index}.pt")
    _barrier(accelerator)


def _load_lora_checkpoint(
    checkpoint: Path,
    *,
    accelerator,
    core,
    optimizer,
    progress,
    rollout_rng,
) -> None:
    import numpy as np
    from safetensors.torch import load_file
    import torch

    meta = json.loads((checkpoint / "lora_checkpoint.json").read_text())
    if meta.get("format") != "lora-state-v1":
        raise ValueError(f"unsupported LoRA checkpoint format: {meta.get('format')}")
    loaded = load_file(str(checkpoint / "lora_weights.safetensors"))
    params = _lora_checkpoint_parameters(core)
    if set(loaded) != set(params):
        raise ValueError("LoRA checkpoint weights do not match adapter parameters")
    with torch.no_grad():
        for name, param in params.items():
            src = loaded[name]
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(f"LoRA checkpoint shape mismatch for {name}")
            param.copy_(src.to(device=param.device, dtype=param.dtype))
    optimizer_state = torch.load(
        checkpoint / "optimizer.pt", map_location="cpu", weights_only=False
    )
    optimizer.load_state_dict(optimizer_state)
    trainer_state = torch.load(
        checkpoint / "trainer_state.pt", map_location="cpu", weights_only=False
    )
    progress.load_state_dict(trainer_state["progress"])
    rollout_rng.load_state_dict(trainer_state["rollout_rng"])
    rng_path = checkpoint / f"rng_rank_{accelerator.process_index}.pt"
    if rng_path.is_file():
        rng_payload = torch.load(rng_path, map_location="cpu", weights_only=False)
        random.setstate(rng_payload["python"])
        np.random.set_state(rng_payload["numpy"])
        torch.set_rng_state(rng_payload["torch"])
        if accelerator.device.type == "cuda" and rng_payload.get("cuda") is not None:
            torch.cuda.set_rng_state(rng_payload["cuda"], accelerator.device)
    _barrier(accelerator)


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temporary.replace(path)


@dataclass
class Progress:
    updates: int = 0
    optimizer_steps: int = 0
    consumed_samples: int = 0
    epoch: int = 0
    offset: int = 0
    old_policy_syncs: int = 0
    updates_since_old_sync: int = 0

    def state_dict(self):
        return vars(self).copy()

    def load_state_dict(self, state):
        for key in vars(self):
            if key in state:
                setattr(self, key, state[key])


def build_plan(config: TrainConfig, samples) -> dict:
    config.validate()
    if not samples:
        raise ValueError("training selection is empty")
    from collections import Counter
    from training.data.video import required_model_frames

    maximum_frames = max(s.canonical_sample["video_num_frames"] for s in samples)
    needed = max(
        required_model_frames(
            int(s.canonical_sample["video_num_frames"]),
            float(s.canonical_sample["video_fps"]),
            config.video,
            model=config.model,
        )
        for s in samples
    )
    if needed > config.video.num_frames:
        raise ValueError(
            f"complete reference videos require video.num_frames >= {needed}"
        )

    prompts_per_update = config.batch_samples
    if config.stage in ("flow_grpo", "diffusion_nft"):
        rl_dict = (
            config.diffusion_nft
            if config.stage == "diffusion_nft"
            else config.flow_grpo
        )
        default_shared = config.stage == "diffusion_nft"
        if (
            rl_dict.get("shared_prompt_group", default_shared)
            and rl_dict.get("min_active_prompts") is not None
        ):
            prompts_per_update = int(rl_dict["min_active_prompts"])

    return {
        "version": "videogym.video.training.v1",
        "config": json.loads(json.dumps(config.to_dict())),
        "sample_count": len(samples),
        "maximum_reference_frames": maximum_frames,
        "maximum_model_frames": needed,
        "task_counts": dict(sorted(Counter(s.task_name for s in samples).items())),
        "planned_updates": min(
            config.max_updates,
            config.epochs * math.ceil(len(samples) / prompts_per_update),
        ),
        "conditioning": "native_first_frame",
        "supervision": "complete_reference_video",
        "reward": (
            "complete_video_task_verifier"
            if config.stage in ("flow_grpo", "diffusion_nft")
            else None
        ),
        "ltx_audio_loss": config.audio_loss if config.model == "ltx-2.3" else None,
    }


def _compatible_plan(previous: dict, current: dict) -> None:
    old, new = previous["config"].copy(), current["config"].copy()
    for cfg in (old, new):
        cfg.pop("resume", None)
    if (
        old != new
        or previous.get("sample_count") != current.get("sample_count")
        or previous.get("task_counts") != current.get("task_counts")
    ):
        raise ValueError(
            "resume requires matching training configuration and dataset selection"
        )


def train(
    config: TrainConfig,
    *,
    samples=None,
    reward=None,
) -> dict:
    import torch
    from accelerate.utils import gather_object, set_seed
    from training.data.manifest import load_training_manifest
    from training.models import build_adapter

    config.validate()
    accelerator = _accelerator(config)
    if config.device == "cuda" and accelerator.device.type != "cuda":
        raise RuntimeError("CUDA training was requested but CUDA is unavailable")
    set_seed(config.seed, device_specific=True)
    samples = (
        samples
        if samples is not None
        else load_training_manifest(
            config.manifest,
            tasks=config.tasks,
            samples_per_task=config.samples_per_task,
        )
    )
    plan = build_plan(config, samples)
    is_flow_grpo = config.stage == "flow_grpo"
    is_diffusion_nft = config.stage == "diffusion_nft"
    is_rl = is_flow_grpo or is_diffusion_nft
    settings = None
    nft_settings = None
    if is_flow_grpo:
        from training.optimization.flow_grpo.math import group_advantages
        from training.optimization.flow_grpo.settings import FlowGRPOSettings
        from training.optimization.flow_grpo.rollout import collect_group
        from training.optimization.flow_grpo.replay import (
            iter_replay_losses,
            select_replay_timesteps,
        )
        from training.optimization.rewards import VerifierReward

        settings = FlowGRPOSettings(**config.flow_grpo)
        if (
            settings.shared_prompt_group
            and settings.group_size % accelerator.num_processes != 0
        ):
            raise ValueError(
                f"shared_prompt_group requires group_size ({settings.group_size}) "
                f"to be divisible by world size ({accelerator.num_processes})"
            )
        if settings.min_active_prompts is not None and not settings.shared_prompt_group:
            raise ValueError("min_active_prompts requires shared_prompt_group=True")
        scorer = reward or VerifierReward()
    elif is_diffusion_nft:
        from training.optimization.diffusion_nft.loss import sync_old_adapter
        from training.optimization.diffusion_nft.rollout import (
            collect_clean_group,
            iter_nft_losses,
            select_nft_timesteps,
        )
        from training.optimization.diffusion_nft.settings import DiffusionNFTSettings
        from training.optimization.flow_grpo.math import group_advantages
        from training.optimization.rewards import VerifierReward

        nft_settings = DiffusionNFTSettings(**config.diffusion_nft)
        if (
            nft_settings.shared_prompt_group
            and nft_settings.group_size % accelerator.num_processes != 0
        ):
            raise ValueError(
                f"shared_prompt_group requires group_size ({nft_settings.group_size}) "
                f"to be divisible by world size ({accelerator.num_processes})"
            )
        if (
            nft_settings.min_active_prompts is not None
            and not nft_settings.shared_prompt_group
        ):
            raise ValueError("min_active_prompts requires shared_prompt_group=True")
        scorer = reward or VerifierReward()
    root = Path(config.output_dir).expanduser().resolve()
    if accelerator.is_main_process:
        if config.resume:
            if not (root / "plan.json").exists():
                raise ValueError("resume output_dir must contain the original plan")
            _compatible_plan(json.loads((root / "plan.json").read_text()), plan)
        elif root.exists() and any(root.iterdir()):
            raise ValueError("new training output_dir must be empty")
        root.mkdir(parents=True, exist_ok=True)
        if not config.resume:
            write_json(root / "plan.json", plan)
    _barrier(accelerator)
    adapter_config = config.to_dict()
    adapter_config["device"] = str(accelerator.device)
    core = build_adapter(adapter_config)
    # Resume retains the original warm-start identity in the sealed plan,
    # but its model/optimizer/RNG initialization comes from the checkpoint.
    if config.warm_start and not config.resume:
        core.load(Path(config.warm_start))
        if is_diffusion_nft:
            sync_old_adapter(core, decay=0.0)
    optimizer = torch.optim.AdamW(
        core.trainable_parameters(),
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay,
    )
    model, optimizer = accelerator.prepare(core, optimizer)
    parameter_groups = (
        core.gradient_groups()
        if hasattr(core, "gradient_groups")
        else {"policy": list(core.trainable_parameters())}
    )
    progress = Progress()
    accelerator.register_for_checkpointing(progress)
    if config.resume:
        checkpoint = Path(config.resume).expanduser().resolve()
        if not (checkpoint / "committed.json").is_file():
            raise ValueError("resume checkpoint is incomplete")
        committed = json.loads((checkpoint / "committed.json").read_text())
        if "seed" in committed and committed["seed"] != config.seed:
            raise ValueError("resume requires matching training seed")
    generator = torch.Generator(device=accelerator.device)
    generator.manual_seed(config.seed + accelerator.process_index)

    # Rollout RNG is part of the same registered recovery state as Torch RNG.
    class RolloutRNG:
        def state_dict(self):
            return {
                "states": gather_object([generator.get_state()]),
                "world_size": accelerator.num_processes,
            }

        def load_state_dict(self, state):
            if state["world_size"] != accelerator.num_processes:
                raise ValueError(
                    "exact rollout RNG recovery requires the original world size"
                )
            generator.set_state(state["states"][accelerator.process_index])

    rollout_rng = RolloutRNG()
    accelerator.register_for_checkpointing(rollout_rng)
    use_lora_checkpoint = config.tuning == "lora" and config.sharding != "fsdp"
    if config.resume:
        # Register every custom object before restoring its state.
        if (checkpoint / "lora_checkpoint.json").is_file():
            if not use_lora_checkpoint:
                raise ValueError(
                    "LoRA-only checkpoint requires non-FSDP LoRA tuning on resume"
                )
            _load_lora_checkpoint(
                checkpoint,
                accelerator=accelerator,
                core=core,
                optimizer=optimizer,
                progress=progress,
                rollout_rng=rollout_rng,
            )
        elif config.sharding == "fsdp":
            _initialize_fsdp_adam_state(optimizer, model, checkpoint)
            with _strict_fsdp1_checkpoint_loading():
                accelerator.load_state(str(checkpoint))
        else:
            accelerator.load_state(str(checkpoint))

    def checkpoint_now():
        destination = root / "checkpoints" / f"step-{progress.updates:08d}"
        _cuda_checkpoint_boundary(accelerator.device)
        _barrier(accelerator)
        if use_lora_checkpoint:
            _save_lora_checkpoint(
                destination,
                accelerator=accelerator,
                core=core,
                optimizer=optimizer,
                progress=progress,
                rollout_rng=rollout_rng,
            )
        else:
            accelerator.save_state(str(destination))
            _barrier(accelerator)
        if accelerator.is_main_process:
            write_json(
                destination / "committed.json",
                {"seed": config.seed, "progress": progress.state_dict()},
            )
            if config.keep_checkpoints:
                committed = sorted(
                    path
                    for path in destination.parent.glob("step-*")
                    if (path / "committed.json").is_file()
                )
                for obsolete in committed[: -config.keep_checkpoints]:
                    shutil.rmtree(obsolete)
        _barrier(accelerator)
        return destination

    def export_weights(destination, committed_checkpoint):
        _cuda_checkpoint_boundary(accelerator.device)
        reuse = (
            config.sharding == "fsdp"
            and config.tuning == "full"
            and callable(getattr(core, "save_checkpoint_weights", None))
        )
        direct_lora = use_lora_checkpoint
        state = None if (reuse or direct_lora) else accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            if reuse:
                core.save_checkpoint_weights(
                    destination, committed_checkpoint / "pytorch_model_fsdp_0"
                )
            else:
                core.save(destination, state_dict=state)
        _barrier(accelerator)

    cached_order_epoch = None
    cached_order = None

    def current_order():
        nonlocal cached_order_epoch, cached_order
        if cached_order_epoch != progress.epoch:
            cached_order = epoch_order(len(samples), config.seed, progress.epoch)
            cached_order_epoch = progress.epoch
        return cached_order

    def take_next_sample_index():
        while progress.epoch < config.epochs:
            order = current_order()
            if progress.offset < len(order):
                index = order[progress.offset]
                progress.offset += 1
                return index
            progress.epoch += 1
            progress.offset = 0
        return None

    def peek_upcoming_sample_indices(count: int) -> list[int]:
        out: list[int] = []
        ep, off = progress.epoch, progress.offset
        while ep < config.epochs and len(out) < count:
            order_ep = (
                current_order()
                if ep == progress.epoch
                else epoch_order(len(samples), config.seed, ep)
            )
            take = min(count - len(out), len(order_ep) - off)
            if take > 0:
                out.extend(order_ep[off : off + take])
                off += take
            else:
                ep += 1
                off = 0
        return out

    def peek_upcoming_rank_indices(count: int) -> list[int]:
        out: list[int] = []
        ep, off = progress.epoch, progress.offset
        while ep < config.epochs and len(out) < count:
            order_ep = (
                current_order()
                if ep == progress.epoch
                else epoch_order(len(samples), config.seed, ep)
            )
            if off >= len(order_ep):
                ep += 1
                off = 0
                continue
            chunk = order_ep[off : off + config.batch_samples]
            off += len(chunk)
            for idx, _ in rank_slots(
                chunk, accelerator.process_index, accelerator.num_processes
            ):
                out.append(idx)
                if len(out) >= count:
                    break
        return out

    last_checkpoint = checkpoint if config.resume else None
    while progress.epoch < config.epochs and progress.updates < plan["planned_updates"]:
        rl_cfg = nft_settings if is_diffusion_nft else settings
        use_dynamic_sampling = bool(
            is_rl
            and rl_cfg is not None
            and rl_cfg.shared_prompt_group
            and rl_cfg.min_active_prompts is not None
        )
        if not use_dynamic_sampling:
            order = current_order()
            indices = order[progress.offset : progress.offset + config.batch_samples]
            if not indices:
                progress.epoch += 1
                progress.offset = 0
                continue
        else:
            indices = []

        optimizer.zero_grad(set_to_none=True)
        lr = learning_rate(config, progress.updates, plan["planned_updates"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        loss_value = torch.zeros((), device=accelerator.device)
        metrics = []
        rollouts = []
        active_rollouts = []
        skipped_zero_var = 0
        nft_metric_totals = {}
        nft_metric_weight = 0.0
        reduced_nft_metrics = {}
        ema_decay_applied = None

        def make_reward_fn(sample, prepared, active_slot, *, return_info: bool = False):
            def reward_fn(video, requested_sample):
                if not active_slot:
                    return (0.0, None) if return_info else 0.0
                mapping = prepared.mappings
                if isinstance(mapping, (list, tuple)):
                    mapping = mapping[0] if mapping else None
                result = scorer.score(requested_sample, video, mapping=mapping)
                evidence = {
                    key: value
                    for key, value in result.metrics.items()
                    if key
                    in (
                        "training_video_mapping",
                        "whole_video_loaded",
                        "whole_video_process_correct",
                        "video_frame_count",
                        "video_candidate_frame_count",
                        "video_contract",
                        "raw_reward_vector",
                        "failure_reason",
                        "hard_gate_failures",
                        "video_process_reason",
                        "verifier_profile",
                    )
                }
                record = {
                    "sample_id": sample.id,
                    "reward": result.reward,
                    "components": result.components,
                    "generated_frame_count": len(video),
                    "metrics": evidence,
                }
                if return_info:
                    return result.reward, record
                metrics.append(record)
                return result.reward

            return reward_fn

        # PyTorch DDP with find_unused_parameters=True skips syncing gradients accumulated
        # inside no_sync() for MoE experts unused on the final microbatch (Issue #69031).
        use_no_sync = config.sharding == "ddp" and config.model != "wan2.2-i2v-a14b"
        no_sync_factory = (
            (lambda: accelerator.no_sync(model)) if use_no_sync else None
        )

        if is_rl and rl_cfg.shared_prompt_group:
            local_group = rl_cfg.group_size // accelerator.num_processes
            active_global_rewards = []
            target_active = rl_cfg.min_active_prompts
            max_probe = (
                rl_cfg.max_rollout_prompts_per_update
                if rl_cfg.max_rollout_prompts_per_update is not None
                else (
                    max(config.batch_samples, 4 * target_active)
                    if target_active is not None
                    else len(indices)
                )
            )
            if hasattr(core, "preencode_prompts") and max_probe > 0:
                upcoming = (
                    peek_upcoming_sample_indices(max_probe)
                    if use_dynamic_sampling
                    else list(indices)
                )
                if upcoming:
                    core.preencode_prompts(
                        [samples[i].prompt for i in upcoming],
                        include_negative=True,
                    )
            slot = 0
            while True:
                if use_dynamic_sampling:
                    if len(active_rollouts) >= target_active or slot >= max_probe:
                        break
                    index = take_next_sample_index()
                    if index is None:
                        break
                    indices.append(index)
                else:
                    if slot >= len(indices):
                        break
                    index = indices[slot]
                sample = samples[index]
                with torch.no_grad():
                    prepared = core.prepare_condition([sample])
                init_latents = None
                if rl_cfg.share_init_noise:
                    init_gen = torch.Generator(device=accelerator.device).manual_seed(
                        config.seed + progress.updates * 1_000_003 + slot
                    )
                    init_latents = torch.randn(
                        prepared.latents.shape,
                        device=prepared.latents.device,
                        dtype=torch.float32,
                        generator=init_gen,
                    )
                model.eval()
                with accelerator.autocast():
                    sigmas = (
                        core.sigma_schedule(rl_cfg.rollout_steps, prepared)
                        if hasattr(core, "sigma_schedule")
                        else None
                    )
                    if is_diffusion_nft:
                        rollout = collect_clean_group(
                            model,
                            sample,
                            make_reward_fn(sample, prepared, True, return_info=True),
                            nft_settings,
                            prepared=prepared,
                            generator=generator,
                            unwrapped_adapter=core,
                            sigmas=sigmas,
                            local_group_size=local_group,
                            init_latents=init_latents,
                            compute_advantages=False,
                        )
                        metrics.extend(rollout.reward_infos)
                    else:
                        rollout = collect_group(
                            model,
                            sample,
                            make_reward_fn(sample, prepared, True),
                            settings,
                            prepared=prepared,
                            generator=generator,
                            unwrapped_adapter=core,
                            sigmas=sigmas,
                            local_group_size=local_group,
                            init_latents=init_latents,
                            compute_advantages=False,
                        )
                del prepared, init_latents
                gathered = gather_object([rollout.rewards.tolist()])
                global_rewards = [value for chunk in gathered for value in chunk]
                global_rewards_t = torch.tensor(global_rewards, dtype=torch.float32)
                slot += 1
                if float(global_rewards_t.max() - global_rewards_t.min()) <= 1e-12:
                    skipped_zero_var += 1
                    del rollout
                    continue
                global_advantages = group_advantages(
                    global_rewards_t,
                    rl_cfg.advantage_epsilon,
                )
                start_slice = accelerator.process_index * local_group
                rollout.advantages = global_advantages[
                    start_slice : start_slice + local_group
                ]
                active_rollouts.append(rollout)
                active_global_rewards.append(global_rewards_t)
            if not indices:
                break
            if is_diffusion_nft and active_rollouts and nft_settings.global_std:
                all_r = torch.cat(active_global_rewards)
                global_std = float(all_r.std(correction=0))
                start_slice = accelerator.process_index * local_group
                for rollout, gr in zip(active_rollouts, active_global_rewards):
                    adv = (gr - gr.mean()) / (global_std + nft_settings.advantage_epsilon)
                    rollout.advantages = adv[start_slice : start_slice + local_group]
            if active_rollouts:
                prompt_weight = 1.0 / len(active_rollouts)
                rollouts = [(item, prompt_weight) for item in active_rollouts]
        else:
            slots = list(
                rank_slots(indices, accelerator.process_index, accelerator.num_processes)
            )
            if (
                config.offload_text_encoder
                and hasattr(core, "preencode_prompts")
                and slots
            ):
                include_neg = config.stage != "sft"
                local_prompts = [samples[idx].prompt for idx, _ in slots]
                needs_encode = (
                    core.has_uncached_prompts(
                        local_prompts, include_negative=include_neg
                    )
                    if hasattr(core, "has_uncached_prompts")
                    else True
                )
                if needs_encode:
                    cache_limit = int(getattr(core, "_PROMPT_CACHE_LIMIT", 1024))
                    budget = max(
                        len(local_prompts),
                        cache_limit - (1 if include_neg else 0),
                    )
                    upcoming = peek_upcoming_rank_indices(min(len(samples), budget))
                    batch_prompts = list(local_prompts)
                    for idx in upcoming:
                        batch_prompts.append(samples[idx].prompt)
                    core.preencode_prompts(batch_prompts, include_negative=include_neg)
            for slot_idx, (index, real) in enumerate(slots):
                sample = samples[index]
                weight = accelerator.num_processes / len(indices) if real else 0.0
                with torch.no_grad():
                    prepared = (
                        core.prepare([sample])
                        if config.stage == "sft"
                        else core.prepare_condition([sample])
                    )
                if config.stage == "sft":
                    sync_now = no_sync_factory is None or slot_idx == len(slots) - 1
                    if sync_now:
                        with accelerator.autocast():
                            loss = model(prepared)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"nonfinite SFT loss for {sample.id}")
                        accelerator.backward(loss * weight)
                    else:
                        with no_sync_factory():
                            with accelerator.autocast():
                                loss = model(prepared)
                            if not torch.isfinite(loss):
                                raise FloatingPointError(
                                    f"nonfinite SFT loss for {sample.id}"
                                )
                            accelerator.backward(loss * weight)
                    loss_value += loss.detach() * weight
                    del prepared
                else:
                    model.eval()
                    with accelerator.autocast():
                        sigmas = (
                            core.sigma_schedule(rl_cfg.rollout_steps, prepared)
                            if hasattr(core, "sigma_schedule")
                            else None
                        )
                        if is_diffusion_nft:
                            rollout = collect_clean_group(
                                model,
                                sample,
                                make_reward_fn(sample, prepared, real, return_info=True),
                                nft_settings,
                                prepared=prepared,
                                generator=generator,
                                unwrapped_adapter=core,
                                sigmas=sigmas,
                            )
                            metrics.extend(rollout.reward_infos)
                            is_zero_var = (
                                (not real)
                                or float(rollout.rewards.max() - rollout.rewards.min())
                                <= 1e-12
                            )
                            if is_zero_var:
                                weight = 0.0
                                if real:
                                    skipped_zero_var += 1
                        else:
                            rollout = collect_group(
                                model,
                                sample,
                                make_reward_fn(sample, prepared, real),
                                settings,
                                prepared=prepared,
                                generator=generator,
                                unwrapped_adapter=core,
                                sigmas=sigmas,
                            )
                    del prepared
                    rollouts.append((rollout, weight))

        norms = []
        group_norms = {name: 0.0 for name in parameter_groups}
        run_replay = True
        if is_rl:
            has_local_signal = any(
                weight > 0 and float(rollout.advantages.abs().max()) > 0
                for rollout, weight in rollouts
            )
            global_signal = float(
                accelerator.reduce(
                    torch.tensor(
                        1.0 if has_local_signal else 0.0, device=accelerator.device
                    ),
                    reduction="sum",
                )
            )
            run_replay = global_signal > 0
            if not run_replay:
                norms.append(0.0)

        def finish_optimizer_step():
            norm = accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if norm is None or not torch.isfinite(norm):
                raise FloatingPointError("missing or nonfinite training gradients")
            norms.append(float(norm))
            for name, parameters in parameter_groups.items():
                pieces = [
                    p.grad.detach().float().square().sum()
                    for p in parameters
                    if p.grad is not None
                ]
                squared = (
                    torch.stack(pieces).sum().to(accelerator.device)
                    if pieces
                    else torch.zeros((), device=accelerator.device)
                )
                squared = accelerator.reduce(
                    squared, reduction="sum" if config.sharding == "fsdp" else "mean"
                )
                group_norms[name] = max(group_norms[name], float(squared.sqrt()))
            if is_rl and float(norm) == 0:
                return False
            optimizer.step()
            if accelerator.optimizer_step_was_skipped:
                raise FloatingPointError("optimizer skipped the update")
            progress.optimizer_steps += 1
            return True

        stepped_this_round = False
        if config.stage == "sft":
            stepped_this_round = finish_optimizer_step()
        elif is_flow_grpo and run_replay:
            replay_epochs = settings.replay_epochs
            for replay_epoch in range(replay_epochs):
                optimizer.zero_grad(set_to_none=True)
                for r_idx, (rollout, weight) in enumerate(rollouts):
                    step_gen = torch.Generator(device="cpu").manual_seed(
                        config.seed
                        + progress.updates * 1_000_003
                        + replay_epoch * 10_007
                        + r_idx * 131
                    )
                    selected_steps = select_replay_timesteps(
                        rollout.sigmas, settings, generator=step_gen
                    )
                    is_last_rollout = r_idx == len(rollouts) - 1
                    with accelerator.autocast():
                        for replay in iter_replay_losses(
                            model,
                            rollout,
                            replace(settings, replay_epochs=1),
                            unwrapped_adapter=core,
                            selected_steps=selected_steps,
                            no_sync_factory=no_sync_factory,
                            sync_last=is_last_rollout,
                        ):
                            if not torch.isfinite(replay.loss):
                                raise FloatingPointError(
                                    f"nonfinite FlowGRPO replay loss for {rollout.sample.id}"
                                )
                            accelerator.backward(replay.loss * replay.weight * weight)
                            loss_value += (
                                replay.loss.detach()
                                * replay.weight
                                * weight
                                / replay_epochs
                            )
                stepped_this_round = finish_optimizer_step() or stepped_this_round
        elif is_diffusion_nft and run_replay:
            replay_epochs = nft_settings.replay_epochs
            num_mb = min(nft_settings.inner_mini_batches, max(1, len(rollouts)))
            chunks = [
                rollouts[i::num_mb] for i in range(num_mb) if rollouts[i::num_mb]
            ]
            active_chunks = 0
            chunk_loss_accum = torch.zeros((), device=accelerator.device)
            for replay_epoch in range(replay_epochs):
                for mb_idx, chunk in enumerate(chunks):
                    optimizer.zero_grad(set_to_none=True)
                    chunk_weight_sum = sum(w for _, w in chunk)
                    global_chunk_weight = float(
                        accelerator.reduce(
                            torch.tensor(
                                chunk_weight_sum,
                                device=accelerator.device,
                                dtype=torch.float32,
                            ),
                            reduction="mean",
                        )
                    )
                    if global_chunk_weight <= 0.0:
                        continue
                    renorm = 1.0 / global_chunk_weight
                    active_chunks += 1
                    for r_idx, (rollout, weight) in enumerate(chunk):
                        step_seed = (
                            config.seed
                            + progress.updates * 1_000_003
                            + replay_epoch * 10_007
                            + mb_idx * 997
                            + r_idx * 131
                        )
                        step_gen = torch.Generator(device="cpu").manual_seed(step_seed)
                        selected_sigmas = select_nft_timesteps(
                            rollout.sigmas, nft_settings, generator=step_gen
                        )
                        is_last_rollout = r_idx == len(chunk) - 1
                        scaled_weight = weight * renorm
                        with accelerator.autocast():
                            for step_item in iter_nft_losses(
                                model,
                                rollout,
                                replace(nft_settings, replay_epochs=1),
                                unwrapped_adapter=core,
                                selected_sigmas=selected_sigmas,
                                generator=generator,
                                group_noise_seed=step_seed,
                                no_sync_factory=no_sync_factory,
                                sync_last=is_last_rollout,
                            ):
                                if not torch.isfinite(step_item.loss):
                                    raise FloatingPointError(
                                        f"nonfinite DiffusionNFT loss for {rollout.sample.id}"
                                    )
                                w_step = step_item.weight * scaled_weight
                                accelerator.backward(step_item.loss * w_step)
                                chunk_loss_accum += step_item.loss.detach() * w_step
                                for mk, mv in step_item.metrics.items():
                                    nft_metric_totals[mk] = (
                                        nft_metric_totals.get(mk, 0.0) + mv * w_step
                                    )
                                nft_metric_weight += w_step
                    stepped_this_round = finish_optimizer_step() or stepped_this_round
            if active_chunks > 0:
                loss_value = chunk_loss_accum / active_chunks
            if nft_metric_totals:
                reduced_weight = float(
                    accelerator.reduce(
                        torch.tensor(
                            nft_metric_weight,
                            device=accelerator.device,
                            dtype=torch.float32,
                        ),
                        reduction="mean",
                    )
                )
                for mk in sorted(nft_metric_totals):
                    reduced_total = float(
                        accelerator.reduce(
                            torch.tensor(
                                nft_metric_totals[mk],
                                device=accelerator.device,
                                dtype=torch.float32,
                            ),
                            reduction="mean",
                        )
                    )
                    if reduced_weight > 0.0:
                        reduced_nft_metrics[mk] = reduced_total / reduced_weight
            if stepped_this_round:
                progress.updates_since_old_sync += 1
                if (
                    progress.updates_since_old_sync
                    >= nft_settings.old_policy_update_interval
                ):
                    ema_decay_applied = nft_settings.ema_decay_at(
                        progress.old_policy_syncs
                    )
                    sync_old_adapter(core, decay=ema_decay_applied)
                    progress.old_policy_syncs += 1
                    progress.updates_since_old_sync = 0

        active_prompt_count = sum(1 for _, w in rollouts if w > 0.0)
        if is_rl and not rl_cfg.shared_prompt_group:
            active_prompt_count = int(
                round(
                    float(
                        accelerator.reduce(
                            torch.tensor(
                                float(active_prompt_count),
                                device=accelerator.device,
                                dtype=torch.float32,
                            ),
                            reduction="sum",
                        )
                    )
                )
            )
            skipped_zero_var = int(
                round(
                    float(
                        accelerator.reduce(
                            torch.tensor(
                                float(skipped_zero_var),
                                device=accelerator.device,
                                dtype=torch.float32,
                            ),
                            reduction="sum",
                        )
                    )
                )
            )
        del active_rollouts, rollouts

        group_updates = {
            name: {"grad_norm": norm} for name, norm in group_norms.items()
        }
        progress.updates += 1
        progress.consumed_samples += len(indices)
        if not use_dynamic_sampling:
            progress.offset += len(indices)
        step_metrics = gather_object(metrics) if is_rl else []
        log = {
            **progress.state_dict(),
            "sample_ids": [samples[i].id for i in indices],
            "loss": float(accelerator.reduce(loss_value, reduction="mean")),
            "learning_rate": lr,
            "grad_norm": max(norms) if norms else 0.0,
            "update_groups": group_updates,
            "rollout_rewards": step_metrics,
        }
        if is_rl:
            log["active_rollout_prompts"] = active_prompt_count
            log["skipped_zero_var_prompts"] = skipped_zero_var
            log["probed_prompts"] = len(indices)
        if is_diffusion_nft and reduced_nft_metrics:
            log["nft_metrics"] = reduced_nft_metrics
            if ema_decay_applied is not None:
                log["old_policy_ema_decay"] = ema_decay_applied
        if accelerator.device.type == "cuda":
            log["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                accelerator.device
            )
            log["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(
                accelerator.device
            )
        if accelerator.is_main_process:
            with (root / "updates.jsonl").open("a") as stream:
                stream.write(json.dumps(log, allow_nan=False) + "\n")
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in log.items()
                        if k not in ("sample_ids", "rollout_rewards")
                    }
                ),
                flush=True,
            )
        if progress.updates % config.save_every == 0:
            last_checkpoint = checkpoint_now()
            if config.tuning == "lora":
                export_weights(
                    root / "adapters" / f"step-{progress.updates:08d}",
                    last_checkpoint,
                )
    if (
        last_checkpoint is None
        or last_checkpoint.name != f"step-{progress.updates:08d}"
    ):
        last_checkpoint = checkpoint_now()
    # This export is the weight-only SFT→RL/inference consumer of the final state.
    export_weights(root / "adapter", last_checkpoint)
    return {
        "output_dir": str(root),
        "progress": progress.state_dict(),
        "checkpoint": str(last_checkpoint),
    }
