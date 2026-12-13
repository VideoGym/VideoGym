from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

RolloutSampler = Literal["ode", "flow_cps", "flow_sde"]
TimestepMode = Literal["schedule", "random"]
EMASchedule = Literal["copy", "warmup", "linear"]
AdvantageMode = Literal["both", "positive_only", "negative_only", "one_only", "binary"]


@dataclass(frozen=True)
class DiffusionNFTSettings:
    group_size: int = 8
    rollout_steps: int = 16
    sampler: RolloutSampler = "ode"
    noise_level: float = 0.0
    share_init_noise: bool = False
    share_forward_noise: bool = False
    shared_prompt_group: bool = True
    rollout_microbatch_size: int = 1
    trace_device: str = "cpu"
    min_active_prompts: int | None = None
    max_rollout_prompts_per_update: int | None = None
    reward_workers: int = 1
    beta: float = 0.1
    adv_clip_max: float = 5.0
    adv_mode: AdvantageMode = "both"
    advantage_epsilon: float = 1e-4
    global_std: bool = False
    use_adaptive_weight: bool = True
    adaptive_weight_min: float = 1e-5
    ref_kl_coef: float = 1e-4
    train_timestep_mode: TimestepMode = "schedule"
    timestep_fraction: float = 0.5
    train_timesteps_per_sample: int | None = None
    replay_epochs: int = 1
    inner_mini_batches: int = 1
    old_policy_update_interval: int = 1
    ema_schedule: EMASchedule = "warmup"
    ema_flat_steps: int = 10
    ema_decay_rate: float = 0.02
    ema_decay_max: float = 0.5

    def __post_init__(self) -> None:
        if self.group_size < 2 or self.rollout_steps < 2:
            raise ValueError(
                "DiffusionNFT requires group_size >= 2 and rollout_steps >= 2"
            )
        if self.sampler not in ("ode", "flow_cps", "flow_sde"):
            raise ValueError("sampler must be 'ode', 'flow_cps', or 'flow_sde'")
        if not math.isfinite(self.noise_level) or self.noise_level < 0:
            raise ValueError("noise_level must be finite and nonnegative")
        if self.sampler == "ode" and self.noise_level != 0.0:
            raise ValueError("ode sampler requires noise_level == 0.0")
        if self.sampler in ("flow_cps", "flow_sde") and self.noise_level <= 0.0:
            raise ValueError(f"{self.sampler} requires positive noise_level")
        if self.sampler == "flow_cps" and self.noise_level > 1.0:
            raise ValueError("flow_cps requires noise_level in (0, 1]")
        if (
            type(self.share_init_noise) is not bool
            or type(self.share_forward_noise) is not bool
            or type(self.shared_prompt_group) is not bool
        ):
            raise ValueError(
                "share_init_noise, share_forward_noise, and shared_prompt_group must be booleans"
            )
        if self.sampler == "ode" and self.share_init_noise:
            raise ValueError(
                "ode sampler cannot use share_init_noise=True because deterministic rollouts "
                "from identical noise yield zero reward variance"
            )
        if self.rollout_microbatch_size < 1 or self.reward_workers < 1:
            raise ValueError("rollout_microbatch_size and reward_workers must be positive")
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
        for name in ("beta", "adv_clip_max", "advantage_epsilon", "adaptive_weight_min"):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.adv_mode not in (
            "both",
            "positive_only",
            "negative_only",
            "one_only",
            "binary",
        ):
            raise ValueError(
                "adv_mode must be 'both', 'positive_only', 'negative_only', 'one_only', or 'binary'"
            )
        if not math.isfinite(self.ref_kl_coef) or self.ref_kl_coef < 0:
            raise ValueError("ref_kl_coef must be finite and nonnegative")
        if type(self.global_std) is not bool or type(self.use_adaptive_weight) is not bool:
            raise ValueError("global_std and use_adaptive_weight must be booleans")
        if self.global_std and not self.shared_prompt_group:
            raise ValueError("global_std=True requires shared_prompt_group=True")
        if self.train_timestep_mode not in ("schedule", "random"):
            raise ValueError("train_timestep_mode must be 'schedule' or 'random'")
        if not 0 < self.timestep_fraction <= 1:
            raise ValueError("timestep_fraction must be in (0, 1]")
        if self.train_timesteps_per_sample is not None and (
            type(self.train_timesteps_per_sample) is not int
            or self.train_timesteps_per_sample < 1
        ):
            raise ValueError("train_timesteps_per_sample must be positive or None")
        if self.replay_epochs < 1 or self.inner_mini_batches < 1:
            raise ValueError("replay_epochs and inner_mini_batches must be positive")
        if self.old_policy_update_interval < 1:
            raise ValueError("old_policy_update_interval must be positive")
        if self.ema_schedule not in ("copy", "warmup", "linear"):
            raise ValueError("ema_schedule must be 'copy', 'warmup', or 'linear'")
        if self.ema_flat_steps < 0:
            raise ValueError("ema_flat_steps must be nonnegative")
        if not math.isfinite(self.ema_decay_rate) or self.ema_decay_rate < 0:
            raise ValueError("ema_decay_rate must be finite and nonnegative")
        if not math.isfinite(self.ema_decay_max) or not 0 <= self.ema_decay_max < 1:
            raise ValueError("ema_decay_max must be finite and in [0, 1)")

    def ema_decay_at(self, refresh_step: int) -> float:
        """EMA decay for updating the shadow 'old' adapter from 'default'."""
        if self.ema_schedule == "copy":
            return 0.0
        if self.ema_schedule == "warmup":
            if refresh_step < self.ema_flat_steps:
                return 0.0
            return min(
                self.ema_decay_max,
                (refresh_step - self.ema_flat_steps) * self.ema_decay_rate,
            )
        return min(self.ema_decay_max, refresh_step * self.ema_decay_rate)
