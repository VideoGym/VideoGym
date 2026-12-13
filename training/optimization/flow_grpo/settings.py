from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

Reduction = Literal["mean", "sum"]
Sampler = Literal["flow_sde", "flow_cps"]
TimestepSampling = Literal["random", "prefix"]


@dataclass(frozen=True)
class FlowGRPOSettings:
    group_size: int = 4
    rollout_steps: int = 10
    noise_level: float = 0.7
    clip_range: float = 0.0001
    advantage_epsilon: float = 1e-4
    replay_epochs: int = 1
    timestep_fraction: float = 1.0
    rollout_microbatch_size: int = 1
    logprob_reduction: Reduction = "mean"
    trace_device: str = "cpu"
    sampler: Sampler = "flow_sde"
    share_init_noise: bool = False
    shared_prompt_group: bool = False
    kl_beta: float = 0.0
    timestep_sampling: TimestepSampling = "random"
    min_active_prompts: int | None = None
    max_rollout_prompts_per_update: int | None = None

    def __post_init__(self) -> None:
        if self.group_size < 2 or self.rollout_steps < 2:
            raise ValueError("FlowGRPO requires group_size >= 2 and rollout_steps >= 2")
        if self.sampler not in ("flow_sde", "flow_cps"):
            raise ValueError("sampler must be 'flow_sde' or 'flow_cps'")
        if not math.isfinite(self.noise_level) or self.noise_level <= 0:
            raise ValueError("FlowGRPO requires positive finite SDE noise_level")
        if self.sampler == "flow_cps" and self.noise_level > 1.0:
            raise ValueError("flow_cps requires noise_level in (0, 1]")
        if (
            not 0 < self.clip_range < 1
            or not math.isfinite(self.advantage_epsilon)
            or self.advantage_epsilon <= 0
        ):
            raise ValueError(
                "clip_range must be in (0,1); advantage_epsilon must be positive and finite"
            )
        if self.replay_epochs < 1 or not 0 < self.timestep_fraction <= 1:
            raise ValueError(
                "replay_epochs must be positive; timestep_fraction must be in (0,1]"
            )
        if self.rollout_microbatch_size < 1:
            raise ValueError("rollout_microbatch_size must be positive")
        if self.logprob_reduction not in ("mean", "sum"):
            raise ValueError("logprob_reduction must be mean or sum")
        if type(self.share_init_noise) is not bool or type(self.shared_prompt_group) is not bool:
            raise ValueError("share_init_noise and shared_prompt_group must be booleans")
        if not math.isfinite(self.kl_beta) or self.kl_beta < 0:
            raise ValueError("kl_beta must be finite and nonnegative")
        if self.timestep_sampling not in ("random", "prefix"):
            raise ValueError("timestep_sampling must be 'random' or 'prefix'")
        if self.min_active_prompts is not None and (
            type(self.min_active_prompts) is not int or self.min_active_prompts < 1
        ):
            raise ValueError("min_active_prompts must be a positive integer or None")
        if self.max_rollout_prompts_per_update is not None and (
            type(self.max_rollout_prompts_per_update) is not int
            or self.max_rollout_prompts_per_update < 1
        ):
            raise ValueError(
                "max_rollout_prompts_per_update must be a positive integer or None"
            )
        if (
            self.min_active_prompts is not None
            and self.max_rollout_prompts_per_update is not None
            and self.max_rollout_prompts_per_update < self.min_active_prompts
        ):
            raise ValueError(
                "max_rollout_prompts_per_update must be >= min_active_prompts"
            )
