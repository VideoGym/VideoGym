from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import Tensor

from training.optimization.flow_grpo.math import (
    clipped_policy_loss,
    transition_kl,
    transition_log_prob,
    transition_statistics,
)
from training.optimization.flow_grpo.rollout import (
    GroupRollout,
    _active_mask,
    _core_adapter,
    _policy_eval,
    _velocity,
)
from training.optimization.flow_grpo.settings import FlowGRPOSettings


@dataclass
class ReplayLoss:
    loss: Tensor
    weight: float  # Sum of weights over an epoch equals one.
    metrics: dict[str, float]
    epoch: int
    step: int
    last_in_epoch: bool


@contextmanager
def _disable_lora_adapters(core: Any) -> Iterator[None]:
    denoisers = getattr(core, "denoisers", None)
    if denoisers is None:
        raise ValueError("kl_beta > 0 requires a LoRA adapter with denoisers")
    entered: list[tuple[str, Any, list[tuple[torch.nn.Parameter, bool]]]] = []
    try:
        for denoiser in denoisers.values():
            grad_flags = [
                (p, p.requires_grad)
                for n, p in denoiser.named_parameters()
                if ".lora_A." in n or ".lora_B." in n
            ]
            ctx_factory = getattr(denoiser, "disable_adapter", None)
            disable_fn = getattr(denoiser, "disable_adapters", None)
            enable_fn = getattr(denoiser, "enable_adapters", None)
            if callable(ctx_factory):
                manager = ctx_factory()
                manager.__enter__()
                entered.append(("ctx", manager, grad_flags))
            elif callable(disable_fn) and callable(enable_fn):
                disable_fn()
                entered.append(("toggle", enable_fn, grad_flags))
            else:
                raise ValueError(
                    "kl_beta > 0 requires PEFT LoRA adapters supporting disable_adapter() or disable_adapters()/enable_adapters()"
                )
        yield
    finally:
        for kind, handle, grad_flags in reversed(entered):
            if kind == "ctx":
                handle.__exit__(None, None, None)
            else:
                handle()
            for param, flag in grad_flags:
                param.requires_grad_(flag)


def select_replay_timesteps(
    sigmas: Tensor,
    settings: FlowGRPOSettings,
    *,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Select denoising step indices for Flow-GRPO replay across all noise levels."""
    total_steps = len(sigmas) - 1
    if total_steps < 1:
        raise ValueError("rollout sigmas must define at least one step")
    # Flow-CPS has std == 0 at the terminal step (sigma_next == 0); exclude that
    # deterministic transition in both prefix and random modes. Flow-SDE remains
    # stochastic at sigma_next == 0 and keeps all total_steps transitions.
    candidate_steps = (
        total_steps - 1
        if settings.sampler == "flow_cps" and total_steps > 1 and float(sigmas[-1]) == 0.0
        else total_steps
    )
    keep = max(1, min(candidate_steps, math.ceil(total_steps * settings.timestep_fraction)))
    if settings.timestep_sampling == "prefix" or keep >= candidate_steps:
        return list(range(keep))
    gen_device = generator.device if generator is not None else torch.device("cpu")
    selected = (
        torch.randperm(candidate_steps, device=gen_device, generator=generator)[:keep]
        .cpu()
        .sort()
        .values
    )
    return selected.tolist()


def iter_replay_losses(
    adapter: Any,
    rollout: GroupRollout,
    settings: FlowGRPOSettings | None = None,
    *,
    unwrapped_adapter: Any | None = None,
    selected_steps: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    no_sync_factory: Callable[[], Any] | None = None,
    sync_last: bool = True,
) -> Iterator[ReplayLoss]:
    """Replay saved state/action pairs with gradients through the current policy."""
    settings = rollout.settings if settings is None else settings
    if (
        settings.sampler != rollout.settings.sampler
        or settings.noise_level != rollout.settings.noise_level
        or settings.logprob_reduction != rollout.settings.logprob_reduction
    ):
        raise ValueError(
            "replay cannot change the sampled transition distribution or logprob reduction"
        )
    core = _core_adapter(adapter, unwrapped_adapter)
    ref_module = (
        core if isinstance(adapter, torch.nn.parallel.DistributedDataParallel) else adapter
    )
    step_indices = (
        list(selected_steps)
        if selected_steps is not None
        else select_replay_timesteps(rollout.sigmas, settings, generator=generator)
    )
    if not step_indices:
        raise ValueError("replay requires at least one selected denoising step")
    trained_steps = len(step_indices)
    sigma_max = float(rollout.sigmas[1])
    core_device = getattr(core, "device", None)
    with _policy_eval(adapter):
        for epoch in range(settings.replay_epochs):
            for batch in rollout.batches:
                count = batch.old_log_probs.shape[0]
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
                advantages = rollout.advantages[
                    batch.start_index : batch.start_index + count
                ].to(device)
                for pos, index in enumerate(step_indices):
                    state = batch.states[index].to(device)
                    action = batch.states[index + 1].to(device)
                    sigma = rollout.sigmas[index].to(device).expand(count)
                    sigma_next = float(rollout.sigmas[index + 1])

                    ref_mean = None
                    if settings.kl_beta > 0:
                        with torch.no_grad(), _disable_lora_adapters(core):
                            ref_velocity = _velocity(
                                ref_module, state, sigma, batch_prepared
                            )
                        ref_mean, _ = transition_statistics(
                            settings.sampler,
                            state,
                            ref_velocity,
                            sigma,
                            sigma_next,
                            settings.noise_level,
                            sigma_max=sigma_max,
                        )

                    is_last_step = (
                        batch is rollout.batches[-1] and pos == trained_steps - 1
                    )
                    step_ctx = (
                        nullcontext()
                        if no_sync_factory is None or (sync_last and is_last_step)
                        else no_sync_factory()
                    )
                    with step_ctx:
                        velocity = _velocity(adapter, state, sigma, batch_prepared)
                        mean, std = transition_statistics(
                            settings.sampler,
                            state,
                            velocity,
                            sigma,
                            sigma_next,
                            settings.noise_level,
                            sigma_max=sigma_max,
                        )
                        active = _active_mask(batch_prepared, state)
                        new_log_prob = transition_log_prob(
                            settings.sampler,
                            action,
                            mean,
                            std,
                            active_mask=active,
                            reduction=settings.logprob_reduction,
                        )
                        loss, metrics = clipped_policy_loss(
                            new_log_prob,
                            batch.old_log_probs[:, index],
                            advantages,
                            settings.clip_range,
                        )
                        if settings.kl_beta > 0 and ref_mean is not None:
                            ref_kl = transition_kl(
                                settings.sampler,
                                mean,
                                ref_mean,
                                std,
                                active_mask=active,
                            )
                            loss = loss + settings.kl_beta * ref_kl
                            metrics["ref_kl"] = ref_kl.detach()
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("nonfinite FlowGRPO replay loss")
                        metrics["loss"] = loss.detach()
                        yield ReplayLoss(
                            loss,
                            count / (len(rollout.rewards) * trained_steps),
                            {name: float(value) for name, value in metrics.items()},
                            epoch,
                            index,
                            is_last_step,
                        )
                del batch_prepared, advantages
