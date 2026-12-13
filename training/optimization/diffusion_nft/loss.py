from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import Tensor


def _masked_mean(values: Tensor, active_mask: Tensor | None) -> Tensor:
    """Reduce per-sample mean across unconstrained coordinates."""
    if active_mask is None:
        return values.flatten(1).mean(dim=1)
    mask = torch.broadcast_to(
        active_mask.to(device=values.device, dtype=torch.bool), values.shape
    )
    count = mask.flatten(1).sum(dim=1)
    if bool((count == 0).any()):
        raise ValueError("each policy sample must have at least one active coordinate")
    total = torch.where(mask, values, torch.zeros((), device=values.device, dtype=values.dtype))
    return total.flatten(1).sum(dim=1) / count.to(values.dtype)


def advantage_to_reward_prob(
    advantages: Tensor,
    adv_clip_max: float,
    *,
    adv_mode: str = "both",
) -> Tensor:
    """Map group-normalized advantages into bounded optimality probabilities r in [0, 1]."""
    clipped = advantages.detach().float().clamp(-adv_clip_max, adv_clip_max)
    if adv_mode == "both":
        pass
    elif adv_mode == "positive_only":
        clipped = clipped.clamp_min(0.0)
    elif adv_mode == "negative_only":
        clipped = clipped.clamp_max(0.0)
    elif adv_mode == "one_only":
        clipped = torch.where(
            clipped > 0.0,
            torch.full_like(clipped, adv_clip_max),
            torch.zeros_like(clipped),
        )
    elif adv_mode == "binary":
        clipped = torch.sign(clipped) * adv_clip_max
    else:
        raise ValueError(f"unsupported adv_mode: {adv_mode}")
    return (clipped / adv_clip_max * 0.5 + 0.5).clamp(0.0, 1.0)


def diffusion_nft_loss(
    v_new: Tensor,
    v_old: Tensor,
    x0: Tensor,
    xt: Tensor,
    sigma: Tensor,
    reward_prob: Tensor,
    *,
    beta: float,
    adv_clip_max: float,
    active_mask: Tensor | None = None,
    use_adaptive_weight: bool = True,
    adaptive_weight_min: float = 1e-5,
    v_ref: Tensor | None = None,
    ref_kl_coef: float = 0.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Forward-process DiffusionNFT objective in x0 space with FP64 adaptive weighting.

    Follows the verified NVlabs/DiffusionNFT, VeRL-Omni, and UniRL formulation:
        v+ = beta * v_new + (1 - beta) * v_old
        v- = (1 + beta) * v_old - beta * v_new
        x0+ = xt - sigma * v+,  x0- = xt - sigma * v-
        L_policy = A * mean(r * L+ / beta + (1 - r) * L- / beta)
    Only unconstrained coordinates (active_mask == True) contribute to the adaptive
    weights, policy MSE, and optional reference velocity MSE.
    """
    v_new_f = v_new.float()
    v_old_f = v_old.detach().float()
    x0_f = x0.detach().float()
    xt_f = xt.detach().float()
    t_exp = sigma.detach().float().reshape(-1, *([1] * (x0_f.ndim - 1)))
    r = reward_prob.detach().to(device=x0_f.device, dtype=torch.float32).reshape(-1)

    v_pos = beta * v_new_f + (1.0 - beta) * v_old_f
    v_neg = (1.0 + beta) * v_old_f - beta * v_new_f
    x0_pos = xt_f - t_exp * v_pos
    x0_neg = xt_f - t_exp * v_neg

    pos_sq = (x0_pos - x0_f).square()
    neg_sq = (x0_neg - x0_f).square()
    if use_adaptive_weight:
        with torch.no_grad():
            w_pos = (
                _masked_mean((x0_pos.double() - x0_f.double()).abs(), active_mask)
                .clamp_min(adaptive_weight_min)
                .float()
            )
            w_neg = (
                _masked_mean((x0_neg.double() - x0_f.double()).abs(), active_mask)
                .clamp_min(adaptive_weight_min)
                .float()
            )
        pos_loss = _masked_mean(pos_sq, active_mask) / w_pos
        neg_loss = _masked_mean(neg_sq, active_mask) / w_neg
    else:
        pos_loss = _masked_mean(pos_sq, active_mask)
        neg_loss = _masked_mean(neg_sq, active_mask)

    policy_per_sample = (r * pos_loss + (1.0 - r) * neg_loss) / beta
    policy_loss = (policy_per_sample * adv_clip_max).mean()

    loss = policy_loss
    metrics: dict[str, Tensor] = {
        "policy_loss": policy_loss.detach(),
        "pos_loss": pos_loss.mean().detach(),
        "neg_loss": neg_loss.mean().detach(),
        "r_mean": r.mean().detach(),
        "old_deviate": _masked_mean((v_new_f - v_old_f).square(), active_mask)
        .mean()
        .detach(),
    }

    if ref_kl_coef > 0.0:
        if v_ref is None:
            raise ValueError("ref_kl_coef > 0 requires reference velocity v_ref")
        ref_kl = _masked_mean(
            (v_new_f - v_ref.detach().float()).square(), active_mask
        ).mean()
        loss = loss + ref_kl_coef * ref_kl
        metrics["ref_kl"] = ref_kl.detach()

    with torch.no_grad():
        x0_old = xt_f - t_exp * v_old_f
        r_col = r.reshape(-1, *([1] * (x0_f.ndim - 1)))
        contraction = adv_clip_max * beta * t_exp * (v_new_f - v_old_f)
        reward_term = adv_clip_max * 2.0 * (r_col - 0.5) * (x0_old - x0_f)
        c_scale = _masked_mean(contraction.abs(), active_mask).mean().clamp_min(1e-30)
        r_scale = _masked_mean(reward_term.abs(), active_mask).mean().clamp_min(1e-30)
        metrics["contraction_scale"] = c_scale
        metrics["reward_term_scale"] = r_scale
        metrics["log10_signal_ratio"] = torch.log10(r_scale) - torch.log10(c_scale)
        metrics["loss"] = loss.detach()

    return loss, metrics


def _has_named_adapter(denoiser: Any, adapter_name: str) -> bool:
    for name, _ in denoiser.named_parameters():
        if f".lora_A.{adapter_name}." in name or f".lora_B.{adapter_name}." in name:
            return True
    return False


def has_old_adapter(core: Any, adapter_name: str = "old") -> bool:
    denoisers = getattr(core, "denoisers", None)
    if denoisers is None:
        return False
    return all(_has_named_adapter(d, adapter_name) for d in denoisers.values())


@contextmanager
def use_adapter(core: Any, adapter_name: str) -> Iterator[None]:
    """Temporarily activate a named PEFT adapter while preserving requires_grad flags."""
    denoisers = getattr(core, "denoisers", None)
    if denoisers is None:
        yield
        return
    switched: list[tuple[Any, Any, list[tuple[torch.nn.Parameter, bool]]]] = []
    try:
        for denoiser in denoisers.values():
            if not _has_named_adapter(denoiser, adapter_name):
                continue
            prev = getattr(denoiser, "active_adapters", None)
            if callable(prev):
                prev = prev()
            if prev is None:
                prev = getattr(denoiser, "active_adapter", "default")
            if isinstance(prev, list):
                prev = prev[0] if len(prev) == 1 else list(prev)
            grad_flags = [
                (p, p.requires_grad)
                for n, p in denoiser.named_parameters()
                if ".lora_A." in n or ".lora_B." in n
            ]
            switched.append((denoiser, prev, grad_flags))
            denoiser.set_adapter(adapter_name)
        yield
    finally:
        for denoiser, prev, grad_flags in reversed(switched):
            try:
                denoiser.set_adapter(prev)
            finally:
                for param, flag in grad_flags:
                    param.requires_grad_(flag)


@torch.no_grad()
def sync_old_adapter(
    core: Any,
    decay: float,
    *,
    source: str = "default",
    target: str = "old",
) -> int:
    """Update frozen shadow LoRA adapter 'old' from trainable 'default' via EMA."""
    denoisers = getattr(core, "denoisers", None)
    if denoisers is None:
        return 0
    updated = 0
    for denoiser in denoisers.values():
        params = dict(denoiser.named_parameters())
        for name, dst in params.items():
            for kind in ("lora_A", "lora_B"):
                marker = f".{kind}.{target}."
                if marker in name:
                    src_name = name.replace(marker, f".{kind}.{source}.", 1)
                    if src_name not in params:
                        raise KeyError(
                            f"missing source LoRA parameter {src_name} for shadow {name}"
                        )
                    src = params[src_name].detach()
                    if decay <= 0.0:
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    else:
                        dst.mul_(decay).add_(
                            src.to(device=dst.device, dtype=dst.dtype),
                            alpha=1.0 - decay,
                        )
                    updated += 1
                    break
    return updated
