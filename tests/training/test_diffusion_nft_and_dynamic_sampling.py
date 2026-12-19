"""Unit tests for DiffusionNFT, Dynamic Sampling settings, and Flow-GRPO random timesteps."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import unittest

from training.configuration.schema import TrainConfig, VideoSpec
from training.optimization.diffusion_nft.settings import DiffusionNFTSettings
from training.optimization.flow_grpo.settings import FlowGRPOSettings

HAS_VISUAL = (
    importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("numpy") is not None
)

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class DiffusionNFTConfigTests(unittest.TestCase):
    def test_schema_accepts_diffusion_nft_with_lora_and_rejects_full(self):
        cfg = TrainConfig(
            model="ltx-2.3",
            pretrained_model_name_or_path="/tmp/ltx",
            manifest="/tmp/train.jsonl",
            output_dir="/tmp/out",
            stage="diffusion_nft",
            tuning="lora",
            offload_text_encoder=True,
            use_max_shift=True,
            video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
        )
        cfg.validate()

        with self.assertRaises(ValueError):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                stage="diffusion_nft",
                tuning="full",
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

        # Reject FSDP for diffusion_nft and for flow_grpo with kl_beta > 0.
        with self.assertRaises(ValueError):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                stage="diffusion_nft",
                tuning="lora",
                sharding="fsdp",
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

        with self.assertRaises(ValueError):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                stage="flow_grpo",
                tuning="lora",
                sharding="fsdp",
                flow_grpo={"kl_beta": 0.01},
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

        # Reject offload_text_encoder on Wan models.
        with self.assertRaises(ValueError):
            TrainConfig(
                model="wan2.2-ti2v-5b",
                pretrained_model_name_or_path="/tmp/wan",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                stage="sft",
                tuning="lora",
                offload_text_encoder=True,
                video=VideoSpec(width=512, height=512, num_frames=81, fps=16.0),
            ).validate()

    @unittest.skipUnless(HAS_VISUAL, "requires numpy and cv2")
    def test_build_plan_uses_min_active_prompts_under_dynamic_sampling(self):
        from training.execution.trainer import build_plan

        @dataclass
        class _FakeSample:
            task_name: str
            canonical_sample: dict

        samples = [
            _FakeSample("task_a", {"video_num_frames": 25, "video_fps": 16.0})
            for _ in range(32)
        ]
        cfg = TrainConfig(
            model="ltx-2.3",
            pretrained_model_name_or_path="/tmp/ltx",
            manifest="/tmp/train.jsonl",
            output_dir="/tmp/out",
            stage="diffusion_nft",
            tuning="lora",
            batch_samples=16,
            epochs=1,
            max_updates=100,
            diffusion_nft={"shared_prompt_group": True, "min_active_prompts": 4},
            video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
        )
        plan = build_plan(cfg, samples)
        # 32 / 4 = 8 updates instead of 32 / 16 = 2.
        self.assertEqual(plan["planned_updates"], 8)

    def test_diffusion_nft_settings_validation_and_ema_schedules(self):
        s = DiffusionNFTSettings(
            group_size=16,
            rollout_steps=16,
            sampler="ode",
            noise_level=0.0,
            min_active_prompts=8,
            max_rollout_prompts_per_update=32,
            beta=0.1,
            adv_clip_max=5.0,
            ref_kl_coef=1e-4,
            ema_schedule="warmup",
            ema_flat_steps=10,
            ema_decay_rate=0.05,
            ema_decay_max=0.5,
        )
        self.assertEqual(s.ema_decay_at(0), 0.0)
        self.assertEqual(s.ema_decay_at(9), 0.0)
        self.assertEqual(s.ema_decay_at(10), 0.0)
        self.assertAlmostEqual(s.ema_decay_at(12), 0.1)
        self.assertAlmostEqual(s.ema_decay_at(50), 0.5)

        with self.assertRaises(ValueError):
            DiffusionNFTSettings(sampler="ode", noise_level=0.5)
        with self.assertRaises(ValueError):
            DiffusionNFTSettings(sampler="ode", noise_level=0.0, share_init_noise=True)
        with self.assertRaises(ValueError):
            DiffusionNFTSettings(global_std=True, shared_prompt_group=False)
        with self.assertRaises(ValueError):
            DiffusionNFTSettings(sampler="flow_cps", noise_level=0.0)
        with self.assertRaises(ValueError):
            DiffusionNFTSettings(min_active_prompts=8, max_rollout_prompts_per_update=4)

    def test_flow_grpo_dynamic_sampling_and_timestep_sampling_validation(self):
        s = FlowGRPOSettings(
            group_size=8,
            rollout_steps=20,
            sampler="flow_cps",
            noise_level=0.7,
            timestep_sampling="random",
            min_active_prompts=8,
            max_rollout_prompts_per_update=24,
        )
        self.assertEqual(s.timestep_sampling, "random")
        with self.assertRaises(ValueError):
            FlowGRPOSettings(timestep_sampling="invalid")
        with self.assertRaises(ValueError):
            FlowGRPOSettings(min_active_prompts=8, max_rollout_prompts_per_update=4)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class DiffusionNFTMathAndPipelineTests(unittest.TestCase):
    def test_reward_prob_and_masked_nft_loss_invariants(self):
        from training.optimization.diffusion_nft.loss import (
            advantage_to_reward_prob,
            diffusion_nft_loss,
        )

        adv = torch.tensor([-10.0, -2.5, 0.0, 2.5, 10.0])
        r = advantage_to_reward_prob(adv, adv_clip_max=5.0)
        torch.testing.assert_close(r, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))

        # Active mask must completely exclude fixed/inactive coordinates.
        torch.manual_seed(0)
        x0 = torch.randn(2, 6)
        xt = torch.randn(2, 6)
        sigma = torch.tensor([0.4, 0.7])
        v_old = torch.randn(2, 6)
        v_ref = torch.randn(2, 6)
        v_new_a = (v_old + 0.05 * torch.randn(2, 6)).detach().requires_grad_(True)
        v_new_b = v_new_a.detach().clone()
        # Corrupt inactive coordinates [:, 4:] massively
        x0_b = x0.clone()
        x0_b[:, 4:] = 1e6
        xt_b = xt.clone()
        xt_b[:, 4:] = -1e6
        v_old_b = v_old.clone()
        v_old_b[:, 4:] = 5e5
        v_ref_b = v_ref.clone()
        v_ref_b[:, 4:] = -5e5
        v_new_b[:, 4:] = 3e5
        v_new_b.requires_grad_(True)
        active = torch.tensor([[True, True, True, True, False, False]]).expand(2, 6)
        rp = torch.tensor([0.8, 0.2])

        loss_a, metrics_a = diffusion_nft_loss(
            v_new_a, v_old, x0, xt, sigma, rp,
            beta=0.1, adv_clip_max=5.0, active_mask=active,
            v_ref=v_ref, ref_kl_coef=1e-4,
        )
        loss_b, metrics_b = diffusion_nft_loss(
            v_new_b, v_old_b, x0_b, xt_b, sigma, rp,
            beta=0.1, adv_clip_max=5.0, active_mask=active,
            v_ref=v_ref_b, ref_kl_coef=1e-4,
        )
        torch.testing.assert_close(loss_a, loss_b)
        loss_a.backward()
        loss_b.backward()
        torch.testing.assert_close(v_new_a.grad[:, :4], v_new_b.grad[:, :4])
        torch.testing.assert_close(v_new_b.grad[:, 4:], torch.zeros(2, 2))
        self.assertTrue(torch.isfinite(metrics_a["log10_signal_ratio"]))

        # When v_new == v_old and r == 0.5, gradient w.r.t. v_new must be exactly zero.
        v_eq = v_old.detach().clone().requires_grad_(True)
        loss_eq, _ = diffusion_nft_loss(
            v_eq, v_old, x0, xt, sigma, torch.tensor([0.5, 0.5]),
            beta=0.5, adv_clip_max=5.0, active_mask=active,
        )
        loss_eq.backward()
        torch.testing.assert_close(v_eq.grad, torch.zeros_like(v_eq.grad), atol=1e-6, rtol=0)

    def test_dual_adapter_rollout_loss_and_ema_sync(self):
        from training.models.common.batch import PreparedBatch
        from training.optimization.diffusion_nft.loss import (
            sync_old_adapter,
            use_adapter,
        )
        from training.optimization.diffusion_nft.rollout import (
            collect_clean_group,
            iter_nft_losses,
        )

        class DualAdapterDenoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(4, 4, bias=False)
                nn.init.eye_(self.base.weight)
                self.base.weight.requires_grad_(False)
                # Mirror PEFT parameter naming: .lora_A.<adapter>.weight / .lora_B.<adapter>.weight
                self.proj = nn.Module()
                self.proj.lora_A = nn.ModuleDict(
                    {"default": nn.Linear(4, 2, bias=False), "old": nn.Linear(4, 2, bias=False)}
                )
                self.proj.lora_B = nn.ModuleDict(
                    {"default": nn.Linear(2, 4, bias=False), "old": nn.Linear(2, 4, bias=False)}
                )
                nn.init.normal_(self.proj.lora_A["default"].weight, std=0.1)
                nn.init.zeros_(self.proj.lora_B["default"].weight)
                self.proj.lora_A["old"].weight.requires_grad_(False)
                self.proj.lora_B["old"].weight.requires_grad_(False)
                self.active_adapter = "default"
                self._disabled = False

            def set_adapter(self, name):
                # Deliberately mutate requires_grad like PEFT to verify use_adapter restores it.
                self.active_adapter = name
                for key in ("default", "old"):
                    self.proj.lora_A[key].weight.requires_grad_(key == name)
                    self.proj.lora_B[key].weight.requires_grad_(key == name)

            @contextmanager
            def disable_adapter(self):
                prev = self._disabled
                self._disabled = True
                try:
                    yield
                finally:
                    self._disabled = prev

            def forward(self, x):
                out = self.base(x)
                if not self._disabled:
                    a = self.proj.lora_A[self.active_adapter]
                    b = self.proj.lora_B[self.active_adapter]
                    out = out + b(a(x))
                return out

        class DummyAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoisers = nn.ModuleDict({"transformer": DualAdapterDenoiser()})
                self.saw_cfg_in_train = False

            def project(self, latents, prepared):
                return latents * (1 - prepared.known_mask)

            def velocity(self, latents, sigma, prepared):
                if torch.is_grad_enabled() and prepared.conditions.get("do_cfg"):
                    self.saw_cfg_in_train = True
                return self.denoisers["transformer"](latents)

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

            def decode(self, latents, prepared):
                return [latents[i].detach().cpu().numpy() for i in range(latents.shape[0])]

        adapter = DummyAdapter()
        count_synced = sync_old_adapter(adapter, decay=0.0)
        self.assertEqual(count_synced, 2)

        # Verify use_adapter preserves requires_grad flags even when set_adapter mutates them.
        with use_adapter(adapter, "old"):
            self.assertEqual(adapter.denoisers["transformer"].active_adapter, "old")
        self.assertEqual(adapter.denoisers["transformer"].active_adapter, "default")
        self.assertTrue(adapter.denoisers["transformer"].proj.lora_A["default"].weight.requires_grad)
        self.assertFalse(adapter.denoisers["transformer"].proj.lora_A["old"].weight.requires_grad)

        prepared = PreparedBatch(
            latents=torch.zeros(1, 4),
            conditions={"do_cfg": True, "guidance_scale": 3.0, "stg_scale": 1.0},
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            known_latents=torch.zeros(1, 4),
        )
        settings = DiffusionNFTSettings(
            group_size=4,
            rollout_steps=4,
            sampler="ode",
            noise_level=0.0,
            share_init_noise=False,
            beta=0.1,
            adv_clip_max=5.0,
            ref_kl_coef=1e-4,
            train_timesteps_per_sample=2,
        )
        gen = torch.Generator().manual_seed(7)
        rewards_iter = iter([1.0, 0.0, 1.0, 0.0])
        rollout = collect_clean_group(
            adapter,
            sample="s0",
            reward_fn=lambda video, s: next(rewards_iter),
            settings=settings,
            prepared=prepared,
            generator=gen,
        )
        self.assertEqual(len(rollout.batches), 4)
        self.assertFalse(rollout.batches[0].prepared.conditions["do_cfg"])
        # Independent noises produce distinct clean latents
        self.assertFalse(
            torch.allclose(rollout.batches[0].clean_latents, rollout.batches[1].clean_latents)
        )

        # Shift default slightly so contraction + reward both fire
        with torch.no_grad():
            adapter.denoisers["transformer"].proj.lora_B["default"].weight.fill_(0.05)

        losses = list(iter_nft_losses(adapter, rollout, settings, generator=gen))
        self.assertEqual(len(losses), 4 * 2)
        total = sum(step.loss * step.weight for step in losses)
        total.backward()
        self.assertFalse(adapter.saw_cfg_in_train)
        self.assertIsNotNone(adapter.denoisers["transformer"].proj.lora_B["default"].weight.grad)
        self.assertIsNone(adapter.denoisers["transformer"].proj.lora_B["old"].weight.grad)
        self.assertTrue(
            bool(torch.isfinite(adapter.denoisers["transformer"].proj.lora_B["default"].weight.grad).all())
        )

        # Verify EMA sync math
        sync_old_adapter(adapter, decay=0.5)
        torch.testing.assert_close(
            adapter.denoisers["transformer"].proj.lora_B["old"].weight,
            torch.full((4, 2), 0.025),
        )

    def test_flow_grpo_random_timestep_selection_covers_low_noise_steps(self):
        from training.optimization.flow_grpo.replay import select_replay_timesteps

        sigmas = torch.linspace(1.0, 0.0, 21)
        cps_random = FlowGRPOSettings(
            rollout_steps=20,
            sampler="flow_cps",
            noise_level=0.7,
            timestep_fraction=0.5,
            timestep_sampling="random",
        )
        seen = set()
        for seed in range(10):
            gen = torch.Generator().manual_seed(seed)
            idx = select_replay_timesteps(sigmas, cps_random, generator=gen)
            self.assertEqual(len(idx), 10)
            self.assertEqual(idx, sorted(idx))
            self.assertNotIn(19, idx)  # Exclude deterministic sigma_next == 0 terminal step
            seen.update(idx)
        self.assertTrue(any(i >= 14 for i in seen))

        # Flow-CPS prefix mode at fraction=1.0 also excludes deterministic terminal step 19.
        cps_prefix_full = FlowGRPOSettings(
            rollout_steps=20,
            sampler="flow_cps",
            noise_level=0.7,
            timestep_fraction=1.0,
            timestep_sampling="prefix",
        )
        self.assertEqual(select_replay_timesteps(sigmas, cps_prefix_full), list(range(19)))

        # Flow-SDE also uses clean deterministic ODE at terminal step 19, so it excludes step 19 too.
        sde_full = FlowGRPOSettings(
            rollout_steps=20,
            sampler="flow_sde",
            noise_level=0.7,
            timestep_fraction=1.0,
            timestep_sampling="random",
        )
        self.assertEqual(select_replay_timesteps(sigmas, sde_full), list(range(19)))

    def test_flow_sde_terminal_step_is_clean_ode_and_workers_preserve_order(self):
        import time
        from training.models.common.batch import PreparedBatch
        from training.optimization.diffusion_nft.rollout import collect_clean_group

        class ConstantVelocityAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoisers = nn.ModuleDict({"transformer": nn.Linear(4, 4, bias=False)})

            def project(self, latents, prepared):
                return latents * (1 - prepared.known_mask)

            def velocity(self, latents, sigma, prepared):
                # Constant velocity = 0.5 on active coords -> clean x0 = x_t - sigma * 0.5
                return torch.full_like(latents, 0.5)

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

            def decode(self, latents, prepared):
                return [latents[i].detach().cpu() for i in range(latents.shape[0])]

        adapter = ConstantVelocityAdapter()
        prepared = PreparedBatch(
            latents=torch.zeros(1, 4),
            conditions={"do_cfg": False},
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            known_latents=torch.zeros(1, 4),
        )
        # With 2 steps [1.0, 0.5, 0.0], step 1 -> 0.5 is stochastic SDE; step 0.5 -> 0.0
        # must be clean Euler ODE projection (no fresh noise or drift bias).
        settings = DiffusionNFTSettings(
            group_size=4,
            rollout_steps=2,
            sampler="flow_sde",
            noise_level=1.0,
            share_init_noise=True,
            reward_workers=2,
        )
        # Verify terminal step determinism by running on a 2-step schedule where step 0 has
        # identical noise (identical seed) and checking exact linear relation on active coords.
        call_order = []

        def ordered_reward(video_tensor, sample):
            idx = len(call_order)
            call_order.append(idx)
            # Reverse sleep so thread 0 finishes after thread 1
            time.sleep(0.02 if idx == 0 else 0.0)
            val = float(video_tensor[0].item())
            return val, {"val": val}

        rollout = collect_clean_group(
            adapter,
            sample="s0",
            reward_fn=ordered_reward,
            settings=settings,
            prepared=prepared,
            sigmas=torch.tensor([1.0, 0.5, 0.0]),
            generator=torch.Generator().manual_seed(123),
        )
        self.assertEqual(len(rollout.reward_infos), 4)
        for i in range(4):
            # reward_infos[i] must match rollout.rewards[i] in rollout index order!
            self.assertAlmostEqual(
                rollout.reward_infos[i]["val"], float(rollout.rewards[i]), places=6
            )
            # Masked coords must stay strictly 0.0
            self.assertTrue(
                torch.allclose(rollout.batches[i].clean_latents[:, 2:], torch.zeros(1, 2))
            )

        # Direct verification of terminal ODE step: compare two runs with same step-0 noise
        # but different step-1 noise (if step 1 consumed noise, outputs would diverge).
        g1 = torch.Generator().manual_seed(42)
        g2 = torch.Generator().manual_seed(42)
        r1 = collect_clean_group(
            adapter,
            sample="s0",
            reward_fn=lambda v, s: 1.0,
            settings=DiffusionNFTSettings(
                group_size=2, rollout_steps=2, sampler="flow_sde", noise_level=0.8,
                share_init_noise=True, rollout_microbatch_size=2,
            ),
            prepared=prepared,
            sigmas=torch.tensor([1.0, 0.5, 0.0]),
            generator=g1,
        )
        # Re-compute exact expected clean latent from step 0 manually using g2
        init_x = torch.randn((1, 4), dtype=torch.float32, generator=g2).repeat(2, 1)
        init_x = adapter.project(init_x, prepared.repeat(2))
        from training.optimization.flow_grpo.math import flow_sde_statistics
        mean0, std0 = flow_sde_statistics(
            init_x, torch.full_like(init_x, 0.5), 1.0, 0.5, 0.8, sigma_max=0.5
        )
        n0 = torch.randn((2, 4), dtype=torch.float32, generator=g2)
        x_mid = adapter.project(mean0 + std0 * n0, prepared.repeat(2))
        expected_x0 = adapter.project(x_mid - 0.5 * torch.full_like(x_mid, 0.5), prepared.repeat(2))
        torch.testing.assert_close(r1.batches[0].clean_latents, expected_x0)

    def test_no_sync_wraps_forward_and_yield_and_ordering_runs_detached_first(self):
        from training.models.common.batch import PreparedBatch
        from training.optimization.diffusion_nft.loss import sync_old_adapter
        from training.optimization.diffusion_nft.rollout import (
            collect_clean_group,
            iter_nft_losses,
        )

        class SpyDenoiser(nn.Module):
            def __init__(self, trace_log):
                super().__init__()
                self.base = nn.Linear(4, 4, bias=False)
                nn.init.eye_(self.base.weight)
                self.base.weight.requires_grad_(False)
                self.proj = nn.Module()
                self.proj.lora_A = nn.ModuleDict(
                    {"default": nn.Linear(4, 2, bias=False), "old": nn.Linear(4, 2, bias=False)}
                )
                self.proj.lora_B = nn.ModuleDict(
                    {"default": nn.Linear(2, 4, bias=False), "old": nn.Linear(2, 4, bias=False)}
                )
                self.proj.lora_A["old"].weight.requires_grad_(False)
                self.proj.lora_B["old"].weight.requires_grad_(False)
                self.active_adapter = "default"
                self._disabled = False
                self.trace_log = trace_log

            def set_adapter(self, name):
                self.active_adapter = name

            @contextmanager
            def disable_adapter(self):
                prev = self._disabled
                self._disabled = True
                try:
                    yield
                finally:
                    self._disabled = prev

            def forward(self, x):
                mode = "ref" if self._disabled else self.active_adapter
                self.trace_log.append((mode, torch.is_grad_enabled()))
                out = self.base(x)
                if not self._disabled:
                    out = out + self.proj.lora_B[self.active_adapter](
                        self.proj.lora_A[self.active_adapter](x)
                    )
                return out

        forward_trace = []
        sync_state = {"in_no_sync": False}
        observed_sync = []

        @contextmanager
        def spy_no_sync():
            sync_state["in_no_sync"] = True
            try:
                yield
            finally:
                sync_state["in_no_sync"] = False

        class SpyAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoisers = nn.ModuleDict({"transformer": SpyDenoiser(forward_trace)})

            def project(self, latents, prepared):
                return latents * (1 - prepared.known_mask)

            def velocity(self, latents, sigma, prepared):
                if torch.is_grad_enabled():
                    observed_sync.append(("fwd", sync_state["in_no_sync"]))
                return self.denoisers["transformer"](latents)

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

            def decode(self, latents, prepared):
                return [latents[i].detach().cpu().numpy() for i in range(latents.shape[0])]

        adapter = SpyAdapter()
        sync_old_adapter(adapter, decay=0.0)
        prepared = PreparedBatch(
            latents=torch.zeros(1, 4),
            conditions={"do_cfg": False},
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            known_latents=torch.zeros(1, 4),
        )
        settings = DiffusionNFTSettings(
            group_size=2,
            rollout_steps=3,
            sampler="ode",
            noise_level=0.0,
            ref_kl_coef=1e-4,
            train_timesteps_per_sample=2,
        )
        rewards = iter([1.0, 0.0])
        rollout = collect_clean_group(
            adapter,
            sample="s0",
            reward_fn=lambda v, s: next(rewards),
            settings=settings,
            prepared=prepared,
            generator=torch.Generator().manual_seed(0),
        )
        forward_trace.clear()
        observed_sync.clear()

        # First rollout in chunk: sync_last=False -> every step must be inside no_sync
        for step in iter_nft_losses(
            adapter, rollout, settings, no_sync_factory=spy_no_sync, sync_last=False
        ):
            observed_sync.append(("bwd", sync_state["in_no_sync"]))
        self.assertTrue(all(flag for _, flag in observed_sync))
        # Verify forward ordering on each of 4 micro-steps: (old, False), (ref, False), (default, True)
        self.assertEqual(len(forward_trace), 4 * 3)
        for i in range(4):
            self.assertEqual(
                forward_trace[3 * i : 3 * i + 3],
                [("old", False), ("ref", False), ("default", True)],
            )

        # Last rollout in chunk: sync_last=True -> only final micro-step skips no_sync
        observed_sync.clear()
        for step in iter_nft_losses(
            adapter, rollout, settings, no_sync_factory=spy_no_sync, sync_last=True
        ):
            observed_sync.append(("bwd", sync_state["in_no_sync"]))
        # 4 steps -> 8 events (fwd, bwd) x 4; first 6 inside no_sync (True), last 2 syncing (False)
        self.assertEqual([flag for _, flag in observed_sync], [True] * 6 + [False] * 2)

    def test_apply_lora_adapter_rejects_mixed_adapter_names(self):
        import json
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from inference.backends.ltx.weights import apply_lora_adapter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "model": "ltx-2.3",
                        "tuning": "lora",
                        "format": "safetensors",
                        "config": {"lora_rank": 2, "lora_alpha": 2},
                    }
                )
            )
            save_file(
                {
                    "denoisers.transformer.proj.lora_A.default.weight": torch.zeros(2, 4),
                    "denoisers.transformer.proj.lora_B.default.weight": torch.zeros(4, 2),
                    "denoisers.transformer.proj.lora_A.old.weight": torch.zeros(2, 4),
                },
                str(root / "trainable_weights.safetensors"),
            )
            weights = {"native.proj.weight": torch.zeros(4, 4)}
            names = {"proj.weight": "native.proj.weight"}
            with self.assertRaises(ValueError):
                apply_lora_adapter(weights, root, names)

    def test_share_forward_noise_cancels_shared_background_gradient(self):
        from training.models.common.batch import PreparedBatch
        from training.optimization.diffusion_nft.rollout import (
            CleanGroupRollout,
            CleanRolloutBatch,
            iter_nft_losses,
        )

        # Settings validation
        with self.assertRaises(ValueError):
            DiffusionNFTSettings(share_forward_noise=1)  # type: ignore[arg-type]

        class BiasAdapter(nn.Module):
            """Linear velocity model v(x) = x + bias so grad w.r.t. bias isolates per-coord signal."""

            def __init__(self, dim: int):
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(1, dim))
                self.seen_xt: list[torch.Tensor] = []

            def project(self, latents, prepared):
                return latents

            def velocity(self, latents, sigma, prepared):
                self.seen_xt.append(latents.detach().clone())
                return latents + self.bias

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

        # Two rollouts share identical background on coords [0..7] and differ ONLY on coord [8..9].
        bg = torch.tensor([[1.5, -0.8, 0.4, 2.1, -1.3, 0.7, -0.2, 1.1]])
        x0_pos = torch.cat([bg, torch.tensor([[1.0, -1.0]])], dim=1)
        x0_neg = torch.cat([bg, torch.tensor([[-1.0, 1.0]])], dim=1)
        prepared = PreparedBatch(
            latents=torch.zeros(1, 10),
            conditions={"do_cfg": False},
            known_mask=torch.zeros(1, 10),
            known_latents=torch.zeros(1, 10),
        )
        settings = DiffusionNFTSettings(
            group_size=2,
            rollout_steps=3,
            sampler="ode",
            noise_level=0.0,
            share_forward_noise=True,
            beta=1.0,
            use_adaptive_weight=False,
            ref_kl_coef=0.0,
            train_timesteps_per_sample=2,
        )
        rollout = CleanGroupRollout(
            sample="s0",
            batches=[
                CleanRolloutBatch(prepared=prepared, start_index=0, clean_latents=x0_pos),
                CleanRolloutBatch(prepared=prepared, start_index=1, clean_latents=x0_neg),
            ],
            sigmas=torch.tensor([0.9, 0.5, 0.0]),
            rewards=torch.tensor([1.0, 0.0]),
            advantages=torch.tensor([1.0, -1.0]),
            settings=settings,
        )

        # Simulate two separate ranks invoking iter_nft_losses with the same group_noise_seed:
        # both must receive identical forward noise per timestep and zero background grad.
        adapter = BiasAdapter(10)
        for step in iter_nft_losses(
            adapter,
            rollout,
            settings,
            selected_sigmas=torch.tensor([0.8, 0.4]),
            group_noise_seed=777,
        ):
            (step.loss * step.weight).backward()
        # Recover noise from xt = (1 - sigma) * x0 + sigma * eps for both batches at t0=0.8 and t1=0.4
        eps_b0_t0 = (adapter.seen_xt[0] - 0.2 * x0_pos) / 0.8
        eps_b1_t0 = (adapter.seen_xt[2] - 0.2 * x0_neg) / 0.8
        eps_b0_t1 = (adapter.seen_xt[1] - 0.6 * x0_pos) / 0.4
        eps_b1_t1 = (adapter.seen_xt[3] - 0.6 * x0_neg) / 0.4
        torch.testing.assert_close(eps_b0_t0, eps_b1_t0)
        torch.testing.assert_close(eps_b0_t1, eps_b1_t1)
        self.assertFalse(torch.allclose(eps_b0_t0, eps_b0_t1))
        # On the 8 shared background coords, grad must cancel identically to 0!
        self.assertLess(float(adapter.bias.grad[0, :8].abs().max()), 1e-6)
        # On the 2 differing reasoning coords, grad must be strongly nonzero (exact value ~0.1024)!
        self.assertGreater(float(adapter.bias.grad[0, 8:].abs().min()), 0.05)

    def test_lightweight_lora_checkpoint_skips_frozen_base_and_roundtrips_state(self):
        import tempfile
        from pathlib import Path
        from safetensors.torch import load_file
        from training.execution.trainer import (
            Progress,
            _load_lora_checkpoint,
            _save_lora_checkpoint,
        )

        class FakeAccelerator:
            is_main_process = True
            num_processes = 1
            process_index = 0
            device = torch.device("cpu")

            def wait_for_everyone(self):
                pass

        class TinyDualLoRA(nn.Module):
            def __init__(self):
                super().__init__()
                self.frozen_base = nn.Linear(32, 32, bias=False)
                self.frozen_base.weight.requires_grad_(False)
                self.proj = nn.Module()
                self.proj.lora_A = nn.ModuleDict(
                    {
                        "default": nn.Linear(32, 4, bias=False),
                        "old": nn.Linear(32, 4, bias=False),
                    }
                )
                self.proj.lora_B = nn.ModuleDict(
                    {
                        "default": nn.Linear(4, 32, bias=False),
                        "old": nn.Linear(4, 32, bias=False),
                    }
                )
                self.proj.lora_A["old"].weight.requires_grad_(False)
                self.proj.lora_B["old"].weight.requires_grad_(False)

        class FakeRolloutRNG:
            def __init__(self, gen):
                self.gen = gen

            def state_dict(self):
                return {"states": [self.gen.get_state()], "world_size": 1}

            def load_state_dict(self, state):
                self.gen.set_state(state["states"][0])

        acc = FakeAccelerator()
        model1 = TinyDualLoRA()
        opt1 = torch.optim.AdamW(
            [p for p in model1.parameters() if p.requires_grad], lr=5e-5
        )
        # Perform one optimizer step so AdamW momentum buffers are populated
        x = torch.randn(2, 32)
        y = model1.proj.lora_B["default"](model1.proj.lora_A["default"](x))
        y.square().mean().backward()
        opt1.step()
        # Give shadow 'old' adapter distinct non-zero weights
        with torch.no_grad():
            model1.proj.lora_A["old"].weight.fill_(0.25)
            model1.proj.lora_B["old"].weight.fill_(-0.125)
        prog1 = Progress(
            updates=10,
            optimizer_steps=10,
            consumed_samples=160,
            epoch=1,
            offset=42,
            old_policy_syncs=10,
            updates_since_old_sync=0,
        )
        gen1 = torch.Generator().manual_seed(999)
        _ = torch.randn(3, generator=gen1)
        rng1 = FakeRolloutRNG(gen1)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "step-00000010"
            _save_lora_checkpoint(
                ckpt,
                accelerator=acc,
                core=model1,
                optimizer=opt1,
                progress=prog1,
                rollout_rng=rng1,
            )
            # Frozen base weights must NOT be saved in lora_weights.safetensors
            saved_tensors = load_file(str(ckpt / "lora_weights.safetensors"))
            self.assertNotIn("frozen_base.weight", saved_tensors)
            self.assertIn("proj.lora_A.default.weight", saved_tensors)
            self.assertIn("proj.lora_A.old.weight", saved_tensors)
            self.assertEqual(len(saved_tensors), 4)

            # Advance gen1 after save to establish expected post-resume sample
            expected_next = torch.randn(4, generator=gen1)

            # Build fresh model/optimizer/progress/rng with different weights and restore
            model2 = TinyDualLoRA()
            with torch.no_grad():
                for p in model2.parameters():
                    p.zero_()
            opt2 = torch.optim.AdamW(
                [p for p in model2.parameters() if p.requires_grad], lr=5e-5
            )
            prog2 = Progress()
            gen2 = torch.Generator().manual_seed(1)
            rng2 = FakeRolloutRNG(gen2)

            _load_lora_checkpoint(
                ckpt,
                accelerator=acc,
                core=model2,
                optimizer=opt2,
                progress=prog2,
                rollout_rng=rng2,
            )
            # Verify exact recovery of default LoRA, shadow old LoRA, optimizer, progress, and RNG
            torch.testing.assert_close(
                model2.proj.lora_A["default"].weight,
                model1.proj.lora_A["default"].weight,
            )
            torch.testing.assert_close(
                model2.proj.lora_B["default"].weight,
                model1.proj.lora_B["default"].weight,
            )
            torch.testing.assert_close(
                model2.proj.lora_A["old"].weight,
                model1.proj.lora_A["old"].weight,
            )
            torch.testing.assert_close(
                model2.proj.lora_B["old"].weight,
                model1.proj.lora_B["old"].weight,
            )
            self.assertEqual(prog2.state_dict(), prog1.state_dict())
            self.assertEqual(len(opt2.state), len(opt1.state))
            for p1, p2 in zip(
                [p for p in model1.parameters() if p.requires_grad],
                [p for p in model2.parameters() if p.requires_grad],
            ):
                torch.testing.assert_close(
                    opt2.state[p2]["exp_avg"], opt1.state[p1]["exp_avg"]
                )
                torch.testing.assert_close(
                    opt2.state[p2]["exp_avg_sq"], opt1.state[p1]["exp_avg_sq"]
                )
            actual_next = torch.randn(4, generator=gen2)
            torch.testing.assert_close(actual_next, expected_next)

    def test_adv_mode_positive_only_eliminates_negative_repulsion_and_keeps_trust_region(self):
        from training.optimization.diffusion_nft.loss import (
            advantage_to_reward_prob,
            diffusion_nft_loss,
        )

        with self.assertRaises(ValueError):
            DiffusionNFTSettings(adv_mode="invalid")  # type: ignore[arg-type]

        adv = torch.tensor([-2.0, -0.5, 0.0, 0.3, 1.0, 2.0])
        r_pos = advantage_to_reward_prob(adv, 1.5, adv_mode="positive_only")
        # Negative/zero advantages map to exact neutral r=0.5; positives scale monotonically to 1.0
        torch.testing.assert_close(r_pos[:3], torch.full((3,), 0.5))
        self.assertGreater(float(r_pos[3]), 0.5)
        self.assertGreater(float(r_pos[4]), float(r_pos[3]))
        self.assertAlmostEqual(float(r_pos[5]), 1.0, places=6)

        # On a negative sample (r=0.5), gradient at v_new == v_old must be identically zero
        x0 = torch.tensor([[1.0, -2.0, 0.5, 1.5]])
        sigma = torch.tensor([0.5])
        noise = torch.tensor([[-0.5, 0.25, 1.0, -0.75]])
        xt = (1.0 - sigma) * x0 + sigma * noise
        v_old = torch.tensor([[0.2, -0.1, 0.4, 0.0]])
        v_new = v_old.clone().requires_grad_(True)
        loss_neg, _ = diffusion_nft_loss(
            v_new,
            v_old,
            x0,
            xt,
            sigma,
            torch.tensor([0.5]),
            beta=0.35,
            adv_clip_max=1.5,
            use_adaptive_weight=True,
        )
        loss_neg.backward()
        self.assertLess(float(v_new.grad.abs().max()), 1e-6)

        # When v_new deviates from v_old on r=0.5, gradient must strictly pull v_new back to v_old
        delta = torch.tensor([[0.3, -0.2, 0.1, -0.4]])
        v_dev = (v_old + delta).detach().requires_grad_(True)
        loss_dev, _ = diffusion_nft_loss(
            v_dev,
            v_old,
            x0,
            xt,
            sigma,
            torch.tensor([0.5]),
            beta=0.35,
            adv_clip_max=1.5,
            use_adaptive_weight=False,
        )
        loss_dev.backward()
        # Negative gradient must align with -delta (pulling back to v_old)
        self.assertGreater(float((v_dev.grad * delta).sum()), 0.0)

        # On a positive sample (r=1.0), negative gradient must point toward true velocity u=(xt-x0)/sigma
        u_true = (xt - x0) / sigma
        v_pos = v_old.clone().requires_grad_(True)
        loss_pos, _ = diffusion_nft_loss(
            v_pos,
            v_old,
            x0,
            xt,
            sigma,
            torch.tensor([1.0]),
            beta=0.35,
            adv_clip_max=1.5,
            use_adaptive_weight=True,
        )
        loss_pos.backward()
        step_dir = -v_pos.grad
        target_dir = u_true - v_old
        self.assertGreater(float((step_dir * target_dir).sum()), 0.0)

    def test_ltx_schema_max_sequence_length_multiple_of_128(self):
        TrainConfig(
            model="ltx-2.3",
            pretrained_model_name_or_path="/tmp/ltx",
            manifest="/tmp/train.jsonl",
            output_dir="/tmp/out",
            max_sequence_length=512,
            video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
        ).validate()
        with self.assertRaisesRegex(ValueError, "multiple of 128"):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                max_sequence_length=500,
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

    def test_ltx_prompt_cache_lru_negative_reservation_and_audio_detach(self):
        from collections import OrderedDict
        from types import SimpleNamespace
        from training.models.common.batch import PreparedBatch
        from training.models.ltx.adapter import LTX23Adapter

        class FakeTokenizer:
            padding_side = "left"

            def __call__(self, text, add_special_tokens=True):
                return SimpleNamespace(input_ids=list(range(max(1, len(text.split())))))

        class FakeConnectors(nn.Module):
            def forward(self, text, attention_mask, padding_side="left"):
                return text, text, attention_mask

        class FakePipe:
            def __init__(self):
                self.encode_calls = []
                self.tokenizer = FakeTokenizer()
                self.text_encoder = None
                self.connectors = FakeConnectors()

            def encode_prompt(self, prompt, do_classifier_free_guidance=False, device="cpu", **kw):
                self.encode_calls.append(prompt[0])
                v = torch.full((1, 2, 4), float(len(self.encode_calls)))
                m = torch.ones((1, 2), dtype=torch.long)
                return v, m, None, None

        adapter = object.__new__(LTX23Adapter)
        nn.Module.__init__(adapter)
        adapter.pipeline = FakePipe()
        adapter.config = {
            "model": "ltx-2.3",
            "dtype": "float32",
            "device": "cpu",
            "offload_text_encoder": True,
            "negative_prompt": "",
            "audio_loss": False,
        }
        adapter._PROMPT_CACHE_LIMIT = 3
        adapter._prompt_cache = OrderedDict()

        # Preencode 4 prompts with include_negative=True -> keeps first 2 + negative "" (total 3).
        encoded = adapter.preencode_prompts(["p1", "p2", "p3", "p4"], include_negative=True)
        self.assertEqual(encoded, 3)
        self.assertIn(("", None), adapter._prompt_cache)
        self.assertFalse(adapter.has_uncached_prompts(["p1", "p2"], include_negative=True))
        self.assertTrue(adapter.has_uncached_prompts(["p3"], include_negative=True))

        # Touch oldest entry ("p1") alongside 2 brand-new keys ("p3", "p4"):
        # "p1" must be promoted to MRU BEFORE inserts so it is NOT evicted and KeyError never fires.
        vt, at, cm = adapter._encode_prompts_cached(["p1", "p3", "p4"], None)
        self.assertEqual(vt.shape, (3, 2, 4))
        self.assertIn(("p1", None), adapter._prompt_cache)

        # Verify velocity() detaches audio branch before torch.cat when audio_enabled=False
        v_lin = nn.Linear(2, 2, bias=False)
        a_lin = nn.Linear(2, 2, bias=False)

        class FakeTransformer(nn.Module):
            config = SimpleNamespace(timestep_scale_multiplier=1000)

            def __init__(self):
                super().__init__()
                self.v_lin = v_lin
                self.a_lin = a_lin

            def forward(self, hidden_states, audio_hidden_states, **kw):
                return self.v_lin(hidden_states), self.a_lin(audio_hidden_states)

        fake_t = FakeTransformer()
        adapter.pipeline.transformer = fake_t
        adapter.denoisers = nn.ModuleDict({"transformer": fake_t})
        prepared = PreparedBatch(
            latents=torch.zeros(1, 4),
            conditions={
                "video_shape": (1, 2),
                "audio_shape": (1, 2),
                "num_frames": 1,
                "height": 1,
                "width": 1,
                "fps": 24.0,
                "audio_num_frames": 1,
                "audio_enabled": False,
                "isolate_modalities": True,
                "encoder_hidden_states": torch.zeros(1, 2, 4),
                "audio_encoder_hidden_states": torch.zeros(1, 2, 4),
                "encoder_attention_mask": None,
                "conditioning_mask": torch.zeros(1, 1),
                "video_coords": None,
                "audio_coords": None,
                "do_cfg": False,
                "do_stg": False,
            },
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            known_latents=torch.zeros(1, 4),
        )
        pred = adapter.velocity(torch.ones(1, 4), torch.tensor([0.5]), prepared)
        loss_no_audio = adapter.reduce_flow_error(pred.square(), prepared)
        loss_no_audio.backward()
        self.assertIsNotNone(v_lin.weight.grad)
        self.assertIsNone(a_lin.weight.grad)

    def test_flow_grpo_sde_terminal_step_is_clean_euler_ode(self):
        from training.models.common.batch import PreparedBatch
        from training.optimization.flow_grpo.rollout import collect_group

        class ConstVelAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoisers = nn.ModuleDict({"transformer": nn.Linear(4, 4, bias=False)})

            def project(self, latents, prepared):
                return latents * (1 - prepared.known_mask)

            def velocity(self, latents, sigma, prepared):
                return torch.full_like(latents, 0.5)

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

            def decode(self, latents, prepared):
                return [latents[i].detach().cpu() for i in range(latents.shape[0])]

        adapter = ConstVelAdapter()
        prepared = PreparedBatch(
            latents=torch.zeros(1, 4),
            conditions={"do_cfg": False},
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            known_latents=torch.zeros(1, 4),
        )
        settings = FlowGRPOSettings(
            group_size=2,
            rollout_steps=2,
            sampler="flow_sde",
            noise_level=0.7,
        )
        gen = torch.Generator().manual_seed(123)
        rollout = collect_group(
            adapter,
            sample="s0",
            reward_fn=lambda v, s: 1.0,
            settings=settings,
            prepared=prepared,
            sigmas=torch.tensor([1.0, 0.5, 0.0]),
            generator=gen,
        )
        for batch in rollout.batches:
            x_half = batch.states[1]
            x_zero = batch.states[2]
            expected_x0 = adapter.project(x_half - 0.5 * 0.5, prepared)
            torch.testing.assert_close(x_zero, expected_x0, atol=1e-6, rtol=0)
            # Terminal log_prob is zero placeholder
            torch.testing.assert_close(batch.old_log_probs[:, -1], torch.zeros(batch.old_log_probs.shape[0]))


if __name__ == "__main__":
    unittest.main()
