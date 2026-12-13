from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import Tensor

from training.optimization.diffusion_nft.loss import (
    advantage_to_reward_prob,
    diffusion_nft_loss,
    has_old_adapter,
    use_adapter,
)
from training.optimization.diffusion_nft.settings import DiffusionNFTSettings
from training.optimization.flow_grpo.math import group_advantages, transition_statistics
from training.optimization.flow_grpo.replay import _disable_lora_adapters
from training.optimization.flow_grpo.rollout import (
    _active_mask,
    _core_adapter,
    _policy_eval,
    _schedule,
    _velocity,
)


@dataclass
class CleanRolloutBatch:
    prepared: Any  # Training-side (guidance-free) PreparedBatch
    start_index: int
    clean_latents: Tensor  # [count, ...], stored on trace_device


@dataclass
class CleanGroupRollout:
    sample: Any
    batches: list[CleanRolloutBatch]
    sigmas: Tensor  # CPU, [steps + 1]
    rewards: Tensor  # CPU, [local_group]
    advantages: Tensor  # CPU, [local_group]
    settings: DiffusionNFTSettings
    reward_infos: list[Any] = field(default_factory=list)


@dataclass
class NFTLossStep:
    loss: Tensor
    weight: float
    metrics: dict[str, float]
    epoch: int
    step_index: int
    last_in_epoch: bool


def collect_clean_group(
    adapter: Any,
    sample: Any,
    reward_fn: Callable[[Any, Any], float],
    settings: DiffusionNFTSettings,
    *,
    prepared: Any | None = None,
    generator: torch.Generator | None = None,
    sigmas: Sequence[float] | Tensor | None = None,
    unwrapped_adapter: Any | None = None,
    local_group_size: int | None = None,
    init_latents: Tensor | None = None,
    compute_advantages: bool = True,
) -> CleanGroupRollout:
    """Collect clean terminal latents x0 with the shadow 'old' policy (solver-agnostic).

    No intermediate reverse trajectory or log probabilities are retained. Rollout may
    use CFG/STG and a fast ODE or low-noise CPS/SDE solver, while the returned
    ``CleanRolloutBatch.prepared`` strips guidance for CFG-free forward training.
    """
    core = _core_adapter(adapter, unwrapped_adapter)
    schedule = _schedule(settings.rollout_steps, sigmas)
    sigma_max = float(schedule[1])
    total_rollouts = (
        settings.group_size if local_group_size is None else int(local_group_size)
    )
    if total_rollouts < 1:
        raise ValueError("local_group_size must be positive")
    rollout_module = (
        core if isinstance(adapter, torch.nn.parallel.DistributedDataParallel) else adapter
    )
    batches: list[CleanRolloutBatch] = []
    decoded_videos: list[Any] = []
    use_old = has_old_adapter(core, "old")
    adapter_ctx = use_adapter(core, "old") if use_old else _null_context()

    with _policy_eval(adapter), torch.no_grad(), adapter_ctx:
        if prepared is None:
            prepare = getattr(core, "prepare_condition", core.prepare)
            prepared = prepare([sample])
        if prepared.latents.shape[0] != 1:
            raise ValueError("collect_clean_group expects a single prepared sample")
        shared_init = init_latents
        if shared_init is None and settings.share_init_noise:
            shared_init = torch.randn(
                prepared.latents.shape,
                device=prepared.latents.device,
                dtype=torch.float32,
                generator=generator,
            )
        train_prepared_single = (
            prepared.without_guidance()
            if hasattr(prepared, "without_guidance")
            else prepared
        )
        if hasattr(train_prepared_single, "to"):
            train_prepared_single = train_prepared_single.to(settings.trace_device)
        for start in range(0, total_rollouts, settings.rollout_microbatch_size):
            count = min(settings.rollout_microbatch_size, total_rollouts - start)
            context = prepared if count == 1 else prepared.repeat(count)
            template = context.latents
            if shared_init is not None:
                latents = shared_init.to(device=template.device, dtype=torch.float32)
                if latents.shape[0] == 1 and count > 1:
                    latents = latents.repeat(count, *([1] * (latents.ndim - 1)))
                elif latents.shape[0] != count:
                    latents = latents[start : start + count]
            else:
                latents = torch.randn(
                    template.shape,
                    device=template.device,
                    dtype=torch.float32,
                    generator=generator,
                )
            latents = core.project(latents, context).float()
            for index in range(settings.rollout_steps):
                sigma = schedule[index].to(latents.device).expand(count)
                sigma_next = float(schedule[index + 1])
                velocity = _velocity(rollout_module, latents, sigma, context).float()
                if settings.sampler == "ode" or sigma_next == 0.0:
                    following = core.project(
                        latents + (sigma_next - sigma.reshape(-1, *([1] * (latents.ndim - 1)))) * velocity,
                        context,
                    ).float()
                else:
                    mean, std = transition_statistics(
                        settings.sampler,
                        latents,
                        velocity,
                        sigma,
                        sigma_next,
                        settings.noise_level,
                        sigma_max=sigma_max,
                    )
                    noise = torch.randn(
                        latents.shape,
                        device=latents.device,
                        dtype=latents.dtype,
                        generator=generator,
                    )
                    following = core.project(mean + std * noise, context).float()
                if not bool(torch.isfinite(following).all()):
                    raise FloatingPointError("nonfinite DiffusionNFT rollout state")
                latents = following
            videos = core.decode(latents, context)
            if len(videos) != count:
                raise ValueError("decode must return one complete video per rollout")
            decoded_videos.extend(videos)
            train_context = (
                train_prepared_single
                if count == 1
                else train_prepared_single.repeat(count)
            )
            batches.append(
                CleanRolloutBatch(
                    prepared=train_context,
                    start_index=start,
                    clean_latents=latents.detach().to(settings.trace_device, copy=True),
                )
            )

    if settings.reward_workers > 1 and len(decoded_videos) > 1:
        with ThreadPoolExecutor(
            max_workers=min(settings.reward_workers, len(decoded_videos))
        ) as pool:
            raw_results = list(
                pool.map(lambda v: reward_fn(v, sample), decoded_videos)
            )
    else:
        raw_results = [reward_fn(video, sample) for video in decoded_videos]
    del decoded_videos

    rewards: list[float] = []
    reward_infos: list[Any] = []
    for item in raw_results:
        if isinstance(item, tuple) and len(item) == 2:
            val, info = item
            rewards.append(float(val))
            if info is not None:
                reward_infos.append(info)
        else:
            rewards.append(float(item))

    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    advantages = (
        group_advantages(reward_tensor, settings.advantage_epsilon)
        if compute_advantages
        else torch.zeros_like(reward_tensor)
    )
    return CleanGroupRollout(
        sample=sample,
        batches=batches,
        sigmas=schedule,
        rewards=reward_tensor,
        advantages=advantages,
        settings=settings,
        reward_infos=reward_infos,
    )


def select_nft_timesteps(
    sigmas: Tensor,
    settings: DiffusionNFTSettings,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return 1D CPU FP32 tensor of forward noise levels sigma in (0, 1]."""
    candidates = sigmas.detach().cpu().float().flatten()
    if candidates.numel() > 1 and float(candidates[-1]) <= 1e-6:
        candidates = candidates[:-1]
    gen_device = generator.device if generator is not None else torch.device("cpu")
    if settings.train_timestep_mode == "schedule":
        n = candidates.numel()
        if settings.train_timesteps_per_sample is not None:
            keep = min(n, settings.train_timesteps_per_sample)
        else:
            keep = max(1, min(n, math.ceil(n * settings.timestep_fraction)))
        perm = torch.randperm(n, device=gen_device, generator=generator)[:keep].cpu()
        return candidates[perm]
    count = (
        settings.train_timesteps_per_sample
        if settings.train_timesteps_per_sample is not None
        else max(1, math.ceil(max(1, candidates.numel()) * settings.timestep_fraction))
    )
    # Sample uniformly in [0.02, 0.98] to avoid singular endpoints at 0 and 1.
    return (
        0.02 + 0.96 * torch.rand(count, device=gen_device, generator=generator)
    ).cpu().float()


def iter_nft_losses(
    adapter: Any,
    rollout: CleanGroupRollout,
    settings: DiffusionNFTSettings | None = None,
    *,
    unwrapped_adapter: Any | None = None,
    selected_sigmas: Tensor | None = None,
    generator: torch.Generator | None = None,
    group_noise_seed: int | None = None,
    no_sync_factory: Callable[[], Any] | None = None,
    sync_last: bool = True,
) -> Iterator[NFTLossStep]:
    """Yield forward-process DiffusionNFT losses over clean rollout latents x0."""
    settings = rollout.settings if settings is None else settings
    core = _core_adapter(adapter, unwrapped_adapter)
    ref_module = (
        core if isinstance(adapter, torch.nn.parallel.DistributedDataParallel) else adapter
    )
    use_old = has_old_adapter(core, "old")
    sigmas = (
        selected_sigmas.detach().cpu().float().flatten()
        if selected_sigmas is not None
        else select_nft_timesteps(rollout.sigmas, settings, generator=generator)
    )
    num_t = int(sigmas.numel())
    if num_t < 1:
        raise ValueError("DiffusionNFT requires at least one training timestep")
    total_local = max(1, len(rollout.rewards))
    core_device = getattr(core, "device", None)

    with _policy_eval(adapter):
        for epoch in range(settings.replay_epochs):
            shared_noises: dict[int, Tensor] = {}
            for batch in rollout.batches:
                count = int(batch.clean_latents.shape[0])
                device = (
                    core_device
                    if core_device is not None
                    else batch.prepared.latents.device
                )
                batch_prepared = (
                    batch.prepared.to(device)
                    if hasattr(batch.prepared, "to")
                    else batch.prepared
                )
                x0 = batch.clean_latents.to(device=device, dtype=torch.float32)
                active = _active_mask(batch_prepared, x0)
                adv = rollout.advantages[
                    batch.start_index : batch.start_index + count
                ].to(device=device, dtype=torch.float32)
                r = advantage_to_reward_prob(
                    adv, settings.adv_clip_max, adv_mode=settings.adv_mode
                )
                for t_idx in range(num_t):
                    sigma = sigmas[t_idx].to(device=device, dtype=torch.float32).expand(count)
                    t_exp = sigma.reshape(-1, *([1] * (x0.ndim - 1)))
                    if settings.share_forward_noise:
                        base_noise = shared_noises.get(t_idx)
                        if base_noise is None:
                            unit_shape = (1, *x0.shape[1:])
                            if group_noise_seed is not None:
                                cpu_gen = torch.Generator(device="cpu").manual_seed(
                                    int(group_noise_seed)
                                    + epoch * 100_003
                                    + t_idx * 1_009
                                )
                                base_noise = torch.randn(
                                    unit_shape,
                                    device="cpu",
                                    dtype=torch.float32,
                                    generator=cpu_gen,
                                )
                            else:
                                gen_device = (
                                    generator.device
                                    if generator is not None
                                    else device
                                )
                                base_noise = torch.randn(
                                    unit_shape,
                                    device=gen_device,
                                    dtype=torch.float32,
                                    generator=generator,
                                ).cpu()
                            shared_noises[t_idx] = base_noise
                        noise = base_noise.to(device=device, dtype=torch.float32).expand_as(x0)
                    else:
                        noise = torch.randn(
                            x0.shape,
                            device=device,
                            dtype=torch.float32,
                            generator=generator,
                        )
                    xt = core.project((1.0 - t_exp) * x0 + t_exp * noise, batch_prepared).float()

                    # Compute detached shadow/reference velocities BEFORE gradient-bearing v_new
                    # so PEFT adapter toggles never mutate requires_grad mid-graph and peak VRAM stays low.
                    v_old = None
                    if use_old:
                        with torch.no_grad(), use_adapter(core, "old"):
                            v_old = _velocity(ref_module, xt, sigma, batch_prepared)

                    v_ref = None
                    if settings.ref_kl_coef > 0.0:
                        with torch.no_grad(), _disable_lora_adapters(core):
                            v_ref = _velocity(ref_module, xt, sigma, batch_prepared)

                    is_last_step = (
                        batch is rollout.batches[-1] and t_idx == num_t - 1
                    )
                    step_ctx = (
                        _null_context()
                        if no_sync_factory is None or (sync_last and is_last_step)
                        else no_sync_factory()
                    )
                    with step_ctx:
                        v_new = _velocity(adapter, xt, sigma, batch_prepared)
                        if v_old is None:
                            v_old = v_new.detach()

                        loss, metrics = diffusion_nft_loss(
                            v_new,
                            v_old,
                            x0,
                            xt,
                            sigma,
                            r,
                            beta=settings.beta,
                            adv_clip_max=settings.adv_clip_max,
                            active_mask=active,
                            use_adaptive_weight=settings.use_adaptive_weight,
                            adaptive_weight_min=settings.adaptive_weight_min,
                            v_ref=v_ref,
                            ref_kl_coef=settings.ref_kl_coef,
                        )
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("nonfinite DiffusionNFT loss")
                        yield NFTLossStep(
                            loss=loss,
                            weight=count / (total_local * num_t),
                            metrics={k: float(v) for k, v in metrics.items()},
                            epoch=epoch,
                            step_index=t_idx,
                            last_in_epoch=is_last_step,
                        )
                del batch_prepared, x0, active, adv, r


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False
