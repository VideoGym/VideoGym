"""Unit tests for dynamic frame bucketing, STG/CFG schema, and Flow-GRPO / Flow-CPS."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import unittest

from training.configuration.schema import TrainConfig, VideoSpec
from training.optimization.flow_grpo.settings import FlowGRPOSettings

try:
    import numpy as np
    HAS_VISUAL = importlib.util.find_spec("cv2") is not None
except ImportError:
    HAS_VISUAL = False

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TrainingSchemaAndSettingsTests(unittest.TestCase):
    def test_video_spec_bucket_and_stretch_validation(self):
        spec = VideoSpec(width=768, height=512, num_frames=241, fps=24.0, temporal_mode="bucket")
        spec.validate("ltx-2.3")
        self.assertEqual(spec.resolved_temporal_stride("ltx-2.3"), 8)
        self.assertEqual(spec.resolved_min_frames("ltx-2.3"), 25)
        self.assertEqual(spec.resolved_min_frames("wan2.2-ti2v-5b"), 5)

        with self.assertRaises(ValueError):
            VideoSpec(num_frames=81, temporal_mode="invalid").validate("wan2.2-ti2v-5b")
        with self.assertRaises(ValueError):
            VideoSpec(num_frames=81, min_frames=24).validate("ltx-2.3")
        with self.assertRaises(ValueError):
            VideoSpec(num_frames=41, min_frames=49).validate("ltx-2.3")

    def test_stg_and_guidance_rescale_validation(self):
        cfg = TrainConfig(
            model="ltx-2.3",
            pretrained_model_name_or_path="/tmp/ltx",
            manifest="/tmp/train.jsonl",
            output_dir="/tmp/out",
            stg_scale=1.0,
            stg_blocks=(28,),
            guidance_rescale=0.7,
            video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
        )
        cfg.validate()

        with self.assertRaises(ValueError):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                stg_scale=1.0,
                stg_blocks=(),
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

        with self.assertRaises(ValueError):
            TrainConfig(
                model="ltx-2.3",
                pretrained_model_name_or_path="/tmp/ltx",
                manifest="/tmp/train.jsonl",
                output_dir="/tmp/out",
                guidance_rescale=1.5,
                video=VideoSpec(width=768, height=512, num_frames=241, fps=24.0),
            ).validate()

    def test_flow_grpo_settings_cps_and_distributed_flags(self):
        settings = FlowGRPOSettings(
            group_size=8,
            rollout_steps=20,
            sampler="flow_cps",
            noise_level=0.7,
            share_init_noise=True,
            shared_prompt_group=True,
            kl_beta=0.01,
        )
        self.assertEqual(settings.sampler, "flow_cps")
        self.assertTrue(settings.shared_prompt_group)

        with self.assertRaises(ValueError):
            FlowGRPOSettings(sampler="flow_cps", noise_level=1.2)
        with self.assertRaises(ValueError):
            FlowGRPOSettings(kl_beta=-0.1)


@unittest.skipUnless(HAS_VISUAL, "requires numpy and cv2")
class DynamicBucketMappingTests(unittest.TestCase):
    def test_ltx_bucket_mapping_matches_native_delivery_exactly(self):
        from inference.backends.ltx.delivery import Delivery, delivery_indices
        from training.data.video import _make_video_mapping, required_model_frames

        spec = VideoSpec(width=768, height=512, num_frames=241, fps=24.0, temporal_mode="bucket")
        for count in range(5, 158, 4):
            with self.subTest(frames=count):
                delivery = Delivery.from_reference_timing(count, 16)
                bucket = required_model_frames(count, 16.0, spec, model="ltx-2.3")
                self.assertEqual(bucket, delivery.native_frames)
                mapping = _make_video_mapping(512, 512, count, 16.0, spec, model="ltx-2.3")
                self.assertEqual(mapping.model_num_frames, delivery.native_frames)
                self.assertEqual(mapping.offset_x, 128)
                self.assertEqual(mapping.offset_y, 0)
                np.testing.assert_array_equal(
                    np.asarray(mapping.source_to_model_indices),
                    delivery_indices(delivery),
                )
                fwd = np.asarray(mapping.model_to_source_indices)
                rev = np.asarray(mapping.source_to_model_indices)
                np.testing.assert_array_equal(fwd[rev], np.arange(count))

    def test_wan_bucket_mapping_pads_trailing_frames_only(self):
        from training.data.video import _make_video_mapping

        spec = VideoSpec(width=512, height=512, num_frames=161, fps=16.0, temporal_mode="bucket")
        mapping = _make_video_mapping(512, 512, 43, 16.0, spec, model="wan2.2-ti2v-5b")
        self.assertEqual(mapping.model_num_frames, 45)
        self.assertEqual(mapping.model_to_source_indices[-3:], (42, 42, 42))
        self.assertEqual(mapping.source_to_model_indices, tuple(range(43)))


@unittest.skipUnless(HAS_TORCH, "requires torch")
class FlowGRPOFlowCPSTests(unittest.TestCase):
    def test_flow_cps_statistics_and_final_step_clean_prediction(self):
        from training.optimization.flow_grpo.math import (
            flow_cps_log_prob,
            flow_cps_statistics,
            transition_kl,
        )

        x = torch.randn(2, 6, requires_grad=False)
        v = torch.randn(2, 6, requires_grad=True)
        mean, std = flow_cps_statistics(x, v, sigma=0.5, sigma_next=0.25, noise_level=0.7)
        self.assertTrue(bool((std > 0).all()))
        action = (mean + std * torch.randn_like(mean)).detach()
        lp = flow_cps_log_prob(action, mean)
        lp.sum().backward()
        self.assertIsNotNone(v.grad)
        self.assertTrue(bool(torch.isfinite(v.grad).all()))

        # Final denoising step (sigma_next=0) produces deterministic pred_x0.
        v_end = torch.randn(2, 6, requires_grad=True)
        mean_end, std_end = flow_cps_statistics(x, v_end, sigma=0.1, sigma_next=0.0, noise_level=0.7)
        self.assertTrue(torch.allclose(std_end, torch.zeros_like(std_end)))
        self.assertTrue(torch.allclose(mean_end, x - 0.1 * v_end))
        lp_end = flow_cps_log_prob(mean_end.detach(), mean_end)
        self.assertTrue(bool(torch.isfinite(lp_end).all()))
        kl = transition_kl("flow_cps", mean_end, mean_end.detach() + 0.1, std_end)
        self.assertGreater(float(kl.detach()), 0.0)

    def test_collect_group_and_replay_with_flow_cps_and_lora_kl(self):
        from training.optimization.flow_grpo.replay import iter_replay_losses
        from training.optimization.flow_grpo.rollout import collect_group

        @dataclass
        class DummyPrepared:
            latents: torch.Tensor
            known_mask: torch.Tensor

            def repeat(self, count: int):
                return DummyPrepared(
                    self.latents.repeat(count, 1),
                    self.known_mask.repeat(count, 1),
                )

        class DummyDenoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(4, 4, bias=False)
                self.delta = nn.Linear(4, 4, bias=False)
                nn.init.eye_(self.base.weight)
                nn.init.zeros_(self.delta.weight)
                self._disabled = False

            @contextmanager
            def disable_adapter(self):
                prev = self._disabled
                self._disabled = True
                try:
                    yield
                finally:
                    self._disabled = prev

            def forward(self, x):
                return self.base(x) if self._disabled else self.base(x) + self.delta(x)

        class DummyAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.denoisers = nn.ModuleDict({"transformer": DummyDenoiser()})

            def project(self, latents, prepared):
                return latents * (1 - prepared.known_mask)

            def velocity(self, latents, sigma, prepared):
                return self.denoisers["transformer"](latents)

            def forward(self, latents, sigma, prepared):
                return self.velocity(latents, sigma, prepared)

            def decode(self, latents, prepared):
                return [latents[i].detach().cpu().numpy() for i in range(latents.shape[0])]

        adapter = DummyAdapter()
        # Mask last 2 coordinates as inactive (like audio when audio_loss=False)
        prepared = DummyPrepared(
            latents=torch.zeros(1, 4),
            known_mask=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        )
        settings = FlowGRPOSettings(
            group_size=4,
            rollout_steps=4,
            sampler="flow_cps",
            noise_level=0.7,
            share_init_noise=True,
            timestep_fraction=0.5,
            kl_beta=0.05,
        )
        gen = torch.Generator().manual_seed(0)
        rewards_iter = iter([1.0, 0.0, 1.0, 0.0])
        rollout = collect_group(
            adapter,
            sample="s0",
            reward_fn=lambda video, s: next(rewards_iter),
            settings=settings,
            prepared=prepared,
            generator=gen,
        )
        # All trajectories share initial latent state under share_init_noise=True
        for batch in rollout.batches[1:]:
            self.assertTrue(torch.allclose(rollout.batches[0].states[0], batch.states[0]))
        # Masked audio coordinates remain pinned to zero throughout rollout
        for batch in rollout.batches:
            for st in batch.states:
                self.assertTrue(torch.allclose(st[:, 2:], torch.zeros_like(st[:, 2:])))

        losses = list(iter_replay_losses(adapter, rollout, settings))
        self.assertEqual(len(losses), 4 * 2)  # 4 microbatches x 2 trained steps
        total = sum(item.loss * item.weight for item in losses)
        total.backward()
        self.assertIsNotNone(adapter.denoisers["transformer"].delta.weight.grad)
        self.assertTrue(bool(torch.isfinite(adapter.denoisers["transformer"].delta.weight.grad).all()))


@unittest.skipUnless(HAS_VISUAL, "requires numpy and cv2")
class RewardSemanticRejectionTests(unittest.TestCase):
    def test_ordinary_candidate_rejections_are_not_scorer_errors(self):
        from training.optimization.rewards import _scoring_failure, _semantic_rejection

        icl_metrics = {
            "verifier_profile": "icl_answer_keyframes_v1",
            "video_frame_count": 25,
            "failure_reason": "answer_commit_erased_or_missing; video_final_state",
            "hard_gate_failures": ["answer_commit_erased_or_missing", "video_final_state"],
        }
        self.assertIsNone(_scoring_failure(icl_metrics))
        self.assertTrue(
            _semantic_rejection(
                "answer_commit_erased_or_missing; video_final_state", icl_metrics
            )
        )

        rearr_metrics = {"video_media_contract_valid": True}
        self.assertIsNone(_scoring_failure(rearr_metrics))
        self.assertTrue(
            _semantic_rejection(
                "formal TI2V delivery failed source-only semantic verification",
                rearr_metrics,
            )
        )

        decode_error_metrics = {
            "verifier_profile": "icl_answer_keyframes_v1",
            "video_frame_count": 0,
            "failure_reason": "decoder crashed",
            "hard_gate_failures": ["video_decode_or_source_replay"],
        }
        self.assertIsNotNone(_scoring_failure(decode_error_metrics))
        self.assertFalse(_semantic_rejection("decoder crashed", decode_error_metrics))


if __name__ == "__main__":
    unittest.main()
