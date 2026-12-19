"""LTX-2.3 first-frame conditioned flow-matching adapter.

VideoGym reference videos are silent task videos. By default ``audio_loss`` is
disabled (matching the VideoGym-LTX-2.3 recipe), while silent audio latents
still participate in the joint LTX-2.3 transformer forward using Diffusers'
native packing, connectors, and positional coordinates.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import math

import numpy as np
import torch
from PIL import Image

from training.models.common.adapter import VideoAdapter
from training.models.common.batch import PreparedBatch, posterior_mode, rgb_video


def _install_native_stg_attn_processors(transformer) -> int:
    """Match ltx_core Attention.forward: skip per-head gating when all_perturbed=True."""
    try:
        from diffusers.models.transformers.transformer_ltx2 import (
            LTX2PerturbedAttnProcessor,
        )
    except Exception:
        return 0

    class _LTX2NativePerturbedAttnProcessor(LTX2PerturbedAttnProcessor):
        def __call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states=None,
            attention_mask=None,
            query_rotary_emb=None,
            key_rotary_emb=None,
            perturbation_mask=None,
            all_perturbed=None,
        ):
            is_all_perturbed = (
                bool(all_perturbed)
                if all_perturbed is not None
                else (
                    bool(torch.all(perturbation_mask == 0))
                    if perturbation_mask is not None
                    else False
                )
            )
            if is_all_perturbed:
                value = attn.to_v(
                    hidden_states
                    if encoder_hidden_states is None
                    else encoder_hidden_states
                )
                hidden_states = attn.to_out[0](value)
                hidden_states = attn.to_out[1](hidden_states)
                return hidden_states
            return super().__call__(
                attn,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
                query_rotary_emb=query_rotary_emb,
                key_rotary_emb=key_rotary_emb,
                perturbation_mask=perturbation_mask,
                all_perturbed=all_perturbed,
            )

    replaced = 0
    for module in transformer.modules():
        proc = getattr(module, "processor", None)
        if type(proc) is LTX2PerturbedAttnProcessor:
            module.set_processor(_LTX2NativePerturbedAttnProcessor())
            replaced += 1
    return replaced


class LTX23Adapter(VideoAdapter):
    _PROMPT_CACHE_LIMIT = 1024

    def __init__(self, pipeline, config):
        super().__init__(pipeline, config)
        for component in ("audio_vae", "connectors"):
            if getattr(pipeline, component, None) is None:
                raise ValueError(f"LTX-2.3 requires its native {component}")
        if getattr(pipeline, "transformer", None) is not None:
            _install_native_stg_attn_processors(pipeline.transformer)
        self._prompt_cache: OrderedDict[
            tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = OrderedDict()

    @torch.no_grad()
    def prepare(self, samples, spec=None):
        return self._prepare(samples, spec, condition_only=False)

    @torch.no_grad()
    def prepare_condition(self, samples, spec=None):
        """Build joint noisy-state shapes and image/text conditions, without targets."""
        return self._prepare(samples, spec, condition_only=True)

    def inference_scheduler(self, steps, prepared):
        """Reuse the native video-token-dependent shift and terminal schedule."""
        from diffusers.pipelines.ltx2.pipeline_ltx2_image2video import (
            calculate_shift,
            retrieve_timesteps,
        )

        if type(steps) is not int or steps < 1:
            raise ValueError("inference steps must be a positive integer")
        scheduler = copy.deepcopy(self.pipeline.scheduler)
        max_seq_len = scheduler.config.get("max_image_seq_len", 4096)
        tokens = (
            max_seq_len
            if self.config.get("use_max_shift", False)
            else prepared.conditions["video_shape"][0]
        )
        mu = calculate_shift(
            tokens,
            scheduler.config.get("base_image_seq_len", 1024),
            max_seq_len,
            scheduler.config.get("base_shift", 0.95),
            scheduler.config.get("max_shift", 2.05),
        )
        retrieve_timesteps(
            scheduler, steps, "cpu", sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu
        )
        return scheduler

    def _populate_prompt_cache(
        self,
        keys: list[tuple[str, int | None]],
        max_sequence_length: int | None,
    ) -> int:
        """Encode any uncached prompt keys into the CPU LRU cache in one offload window."""
        pipe = self.pipeline
        offload = bool(self.config.get("offload_text_encoder", False))
        encode_kwargs = {}
        if max_sequence_length is not None:
            encode_kwargs["max_sequence_length"] = int(max_sequence_length)
        unique_keys = list(dict.fromkeys(keys))
        if len(unique_keys) > self._PROMPT_CACHE_LIMIT:
            raise ValueError(
                f"requested {len(unique_keys)} unique prompts exceeds cache limit "
                f"{self._PROMPT_CACHE_LIMIT}"
            )
        # Touch existing hits first so newly inserted keys never evict entries needed now.
        missing = []
        for k in unique_keys:
            if k in self._prompt_cache:
                self._prompt_cache.move_to_end(k)
            else:
                missing.append(k)
        if not missing:
            return 0
        if getattr(pipe, "tokenizer", None) is not None:
            limit = int(max_sequence_length or 1024)
            for prompt_text, _ in missing:
                if len(pipe.tokenizer(prompt_text, add_special_tokens=True).input_ids) > limit:
                    raise ValueError(
                        f"prompt exceeds LTX max_sequence_length={limit}; increase max_sequence_length"
                    )
        moved = False
        if offload:
            if getattr(pipe, "text_encoder", None) is not None:
                pipe.text_encoder.to(self.device)
                moved = True
            if getattr(pipe, "connectors", None) is not None:
                pipe.connectors.to(self.device)
                moved = True
        try:
            for key in missing:
                prompt_text, _ = key
                text, attention_mask, _, _ = pipe.encode_prompt(
                    prompt=[prompt_text],
                    do_classifier_free_guidance=False,
                    device=self.device,
                    **encode_kwargs,
                )
                padding_side = getattr(pipe.tokenizer, "padding_side", "left")
                video_t, audio_t, conn_mask = pipe.connectors(
                    text,
                    attention_mask,
                    padding_side=padding_side,
                )
                self._prompt_cache[key] = (
                    video_t.detach().to("cpu", dtype=self.compute_dtype),
                    audio_t.detach().to("cpu", dtype=self.compute_dtype),
                    conn_mask.detach().to("cpu"),
                )
                while len(self._prompt_cache) > self._PROMPT_CACHE_LIMIT:
                    self._prompt_cache.popitem(last=False)
        finally:
            if moved:
                if getattr(pipe, "text_encoder", None) is not None:
                    pipe.text_encoder.to("cpu")
                if getattr(pipe, "connectors", None) is not None:
                    pipe.connectors.to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return len(missing)

    def has_uncached_prompts(
        self,
        prompt_list: list[str],
        *,
        include_negative: bool = True,
    ) -> bool:
        """Return True if any requested prompt is missing from the CPU prompt cache."""
        if not bool(self.config.get("offload_text_encoder", False)):
            return False
        max_sequence_length = self.config.get("max_sequence_length")
        if max_sequence_length is not None:
            max_sequence_length = int(max_sequence_length)
        needed = list(dict.fromkeys(prompt_list))
        if include_negative:
            neg = self.config.get("negative_prompt") or ""
            if neg not in needed:
                needed.append(neg)
        return any((p, max_sequence_length) not in self._prompt_cache for p in needed)

    @torch.no_grad()
    def preencode_prompts(
        self,
        prompt_list: list[str],
        *,
        include_negative: bool = True,
    ) -> int:
        """Batch-encode upcoming prompts into CPU cache in a single Gemma-3 offload."""
        if not bool(self.config.get("offload_text_encoder", False)):
            return 0
        max_sequence_length = self.config.get("max_sequence_length")
        if max_sequence_length is not None:
            max_sequence_length = int(max_sequence_length)
        unique_prompts = list(dict.fromkeys(prompt_list))
        if include_negative:
            neg = self.config.get("negative_prompt") or ""
            unique_prompts = [p for p in unique_prompts if p != neg]
            unique_prompts = unique_prompts[: max(0, self._PROMPT_CACHE_LIMIT - 1)]
            unique_prompts.append(neg)
        else:
            unique_prompts = unique_prompts[: self._PROMPT_CACHE_LIMIT]
        keys = [(p, max_sequence_length) for p in unique_prompts]
        return self._populate_prompt_cache(keys, max_sequence_length)

    def _encode_prompts_cached(self, prompt_list: list[str], max_sequence_length: int | None):
        """Encode prompts through Gemma-3 + connectors with CPU LRU cache and optional offload."""
        keys = [(p, max_sequence_length) for p in prompt_list]
        self._populate_prompt_cache(keys, max_sequence_length)
        v_list, a_list, m_list = [], [], []
        for key in keys:
            self._prompt_cache.move_to_end(key)
            vt, at, cm = self._prompt_cache[key]
            v_list.append(vt)
            a_list.append(at)
            m_list.append(cm)
        return (
            torch.cat(v_list, dim=0).to(device=self.device, dtype=self.compute_dtype),
            torch.cat(a_list, dim=0).to(device=self.device, dtype=self.compute_dtype),
            torch.cat(m_list, dim=0).to(device=self.device),
        )

    def _prepare(self, samples, spec, condition_only):
        samples, media, videos, images, prompts, spec = self._prepare_media(
            samples, spec, condition_only
        )
        pipe = self.pipeline
        batch, _, frame_count, height, width = videos.shape
        fps = float(spec["fps"] if isinstance(spec, dict) else spec.fps)
        spatial = pipe.vae_spatial_compression_ratio
        temporal = pipe.vae_temporal_compression_ratio
        if (
            height % (spatial * pipe.transformer_spatial_patch_size)
            or width % (spatial * pipe.transformer_spatial_patch_size)
            or (frame_count - 1) % temporal
        ):
            raise ValueError(
                f"LTX requires spatial multiples of {spatial} and {temporal}N+1 frames"
            )
        latent_frames = (frame_count - 1) // temporal + 1
        latent_height, latent_width = height // spatial, width // spatial
        if condition_only:
            clean_video = torch.zeros(
                (
                    batch,
                    pipe.transformer.config.in_channels,
                    latent_frames,
                    latent_height,
                    latent_width,
                ),
                device=self.device,
            )
        else:
            raw_video = posterior_mode(
                pipe.vae.encode(videos.to(pipe.vae.dtype))
            ).float()
            clean_video = pipe._normalize_latents(
                raw_video,
                pipe.vae.latents_mean,
                pipe.vae.latents_std,
                pipe.vae.config.scaling_factor,
            )
        clean_video = pipe._pack_latents(
            clean_video,
            pipe.transformer_spatial_patch_size,
            pipe.transformer_temporal_patch_size,
        ).float()
        conditioned, masks = [], []
        for image in images:
            pixels = pipe.video_processor.preprocess(
                Image.fromarray(image), height=height, width=width
            )
            fixed, mask = pipe.prepare_latents(
                image=pixels.to(self.device, dtype=pipe.vae.dtype),
                batch_size=1,
                num_channels_latents=pipe.transformer.config.in_channels,
                height=height,
                width=width,
                num_frames=frame_count,
                dtype=torch.float32,
                device=self.device,
            )
            conditioned.append(fixed)
            masks.append(mask)
        known_video = torch.cat(conditioned)
        conditioning_mask = torch.cat(masks)
        audio_enabled = bool(self.config.get("audio_loss", False))
        audio_dim = (
            pipe.audio_vae.config.latent_channels
            * pipe.audio_vae.config.mel_bins
            // pipe.audio_vae_mel_compression_ratio
        )
        if audio_enabled:
            audio_frames = max(
                1,
                round(
                    frame_count
                    / fps
                    * pipe.audio_sampling_rate
                    / pipe.audio_hop_length
                    / pipe.audio_vae_temporal_compression_ratio
                ),
            )
            if condition_only:
                clean_audio = torch.zeros(
                    (batch, audio_frames, audio_dim), device=self.device
                )
            else:
                mel_frames = (
                    audio_frames - 1
                ) * pipe.audio_vae_temporal_compression_ratio + 1
                mel = torch.full(
                    (
                        batch,
                        pipe.audio_vae.config.in_channels,
                        mel_frames,
                        pipe.audio_vae.config.mel_bins,
                    ),
                    math.log(1e-5),
                    device=self.device,
                    dtype=pipe.audio_vae.dtype,
                )
                raw_audio = posterior_mode(pipe.audio_vae.encode(mel)).float()
                clean_audio = pipe._pack_audio_latents(raw_audio)
                clean_audio = pipe._normalize_audio_latents(
                    clean_audio,
                    pipe.audio_vae.latents_mean,
                    pipe.audio_vae.latents_std,
                ).float()
            if clean_audio.shape[1] != audio_frames:
                raise ValueError(
                    "audio VAE temporal dimensions disagree with native pipeline"
                )
        else:
            # Video-only training and RL isolate modalities, so a single zero
            # audio placeholder avoids audio compute without affecting video.
            audio_frames = 1
            clean_audio = torch.zeros(
                (batch, audio_frames, audio_dim), device=self.device
            )
        guidance = self._guidance_scale("guidance_scale", 3.0)
        audio_guidance = self._guidance_scale("audio_guidance_scale", 7.0)
        stg_scale = self._guidance_scale("stg_scale", 0.0)
        stg_blocks = tuple(int(b) for b in (self.config.get("stg_blocks") or ()))
        guidance_rescale = self._guidance_scale("guidance_rescale", 0.0)
        do_cfg = condition_only and (
            guidance != 1 or (audio_enabled and audio_guidance != 1)
        )
        do_stg = condition_only and stg_scale > 0 and bool(stg_blocks)
        negative_prompt = self.config.get("negative_prompt") or ""
        max_sequence_length = self.config.get("max_sequence_length")
        if max_sequence_length is not None:
            max_sequence_length = int(max_sequence_length)
        if bool(self.config.get("offload_text_encoder", False)):
            n_pos = len(prompts)
            if do_cfg:
                all_v, all_a, all_m = self._encode_prompts_cached(
                    list(prompts) + [negative_prompt], max_sequence_length
                )
                video_text, audio_text, connector_mask = (
                    all_v[:n_pos],
                    all_a[:n_pos],
                    all_m[:n_pos],
                )
                neg_v = all_v[n_pos:].repeat(n_pos, *([1] * (all_v.ndim - 1)))
                neg_a = all_a[n_pos:].repeat(n_pos, *([1] * (all_a.ndim - 1)))
                neg_m = all_m[n_pos:].repeat(n_pos, *([1] * (all_m.ndim - 1)))
                negative_context = {
                    "negative_encoder_hidden_states": neg_v,
                    "negative_audio_encoder_hidden_states": neg_a,
                    "negative_encoder_attention_mask": neg_m,
                }
            else:
                video_text, audio_text, connector_mask = self._encode_prompts_cached(
                    list(prompts), max_sequence_length
                )
                negative_context = {}
        else:
            encode_kwargs = {}
            if max_sequence_length is not None:
                encode_kwargs["max_sequence_length"] = max_sequence_length
            if getattr(pipe, "tokenizer", None) is not None:
                limit = int(max_sequence_length or 1024)
                checked = list(prompts)
                if do_cfg and negative_prompt:
                    checked.append(negative_prompt)
                for item in checked:
                    if len(pipe.tokenizer(item, add_special_tokens=True).input_ids) > limit:
                        raise ValueError(
                            f"prompt exceeds LTX max_sequence_length={limit}; increase max_sequence_length"
                        )
            text, attention_mask, negative_text, negative_mask = pipe.encode_prompt(
                prompt=prompts,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=do_cfg,
                device=self.device,
                **encode_kwargs,
            )
            if do_cfg:
                text = torch.cat([negative_text, text])
                attention_mask = torch.cat([negative_mask, attention_mask])
            video_text, audio_text, connector_mask = pipe.connectors(
                text,
                attention_mask,
                padding_side=getattr(pipe.tokenizer, "padding_side", "left"),
            )
            negative_context = {}
            if do_cfg:
                negative_video_text, video_text = video_text.chunk(2)
                negative_audio_text, audio_text = audio_text.chunk(2)
                negative_connector_mask, connector_mask = connector_mask.chunk(2)
                negative_context = {
                    "negative_encoder_hidden_states": negative_video_text.to(
                        self.compute_dtype
                    ),
                    "negative_audio_encoder_hidden_states": negative_audio_text.to(
                        self.compute_dtype
                    ),
                    "negative_encoder_attention_mask": negative_connector_mask,
                }
        if connector_mask is not None and bool((connector_mask == 1).all()):
            connector_mask = None
        if "negative_encoder_attention_mask" in negative_context:
            neg_m_val = negative_context["negative_encoder_attention_mask"]
            if neg_m_val is not None and bool((neg_m_val == 1).all()):
                negative_context["negative_encoder_attention_mask"] = None
        video_coords = pipe.transformer.rope.prepare_video_coords(
            batch, latent_frames, latent_height, latent_width, self.device, fps=fps
        )
        audio_coords = pipe.transformer.audio_rope.prepare_audio_coords(
            batch, audio_frames, self.device
        )
        conditions = {
            "video_shape": tuple(clean_video.shape[1:]),
            "audio_shape": tuple(clean_audio.shape[1:]),
            "num_frames": latent_frames,
            "height": latent_height,
            "width": latent_width,
            "fps": fps,
            "audio_num_frames": audio_frames,
            "audio_enabled": audio_enabled,
            "isolate_modalities": not audio_enabled,
            "encoder_hidden_states": video_text.to(self.compute_dtype),
            "audio_encoder_hidden_states": audio_text.to(self.compute_dtype),
            "encoder_attention_mask": connector_mask,
            "conditioning_mask": conditioning_mask,
            "video_coords": video_coords,
            "audio_coords": audio_coords,
            "do_cfg": do_cfg,
            "guidance_scale": guidance,
            "audio_guidance_scale": audio_guidance,
            "do_stg": do_stg,
            "stg_scale": stg_scale,
            "stg_blocks": stg_blocks,
            "guidance_rescale": guidance_rescale,
            **negative_context,
        }
        clean = torch.cat([clean_video.flatten(1), clean_audio.flatten(1)], dim=1)
        video_mask = conditioning_mask.unsqueeze(-1).expand_as(clean_video).flatten(1)
        audio_known = (
            torch.zeros_like(clean_audio.flatten(1))
            if audio_enabled
            else torch.ones_like(clean_audio.flatten(1))
        )
        known_mask = torch.cat([video_mask, audio_known], dim=1)
        known = torch.cat(
            [known_video.flatten(1), torch.zeros_like(clean_audio.flatten(1))], dim=1
        )
        return PreparedBatch(
            clean,
            conditions,
            known_mask,
            known,
            mappings=[item.mapping for item in media],
            samples=list(samples),
        )

    @staticmethod
    def split_state(latents, prepared):
        video_shape, audio_shape = (
            prepared.conditions["video_shape"],
            prepared.conditions["audio_shape"],
        )
        count = math.prod(video_shape)
        video = latents[:, :count].reshape(latents.shape[0], *video_shape)
        audio = latents[:, count:].reshape(latents.shape[0], *audio_shape)
        return video, audio

    @staticmethod
    def _rescale_guidance(guided, conditioned, factor):
        if factor <= 0:
            return guided
        dims = tuple(range(1, guided.ndim))
        std_cond = conditioned.std(dim=dims, keepdim=True)
        std_guided = guided.std(dim=dims, keepdim=True)
        scaled = guided * (std_cond / std_guided.clamp_min(1e-6))
        return factor * scaled + (1.0 - factor) * guided

    def velocity(self, latents, sigma, prepared):
        pipe, context = self.pipeline, prepared.conditions
        sigma = self._sigmas(sigma, latents.shape[0])
        video_in, audio_in = self.split_state(
            self.project(latents, prepared), prepared
        )
        multiplier = getattr(pipe.transformer.config, "timestep_scale_multiplier", 1000)
        timestep = sigma * multiplier
        video_text = context["encoder_hidden_states"]
        audio_text = context["audio_encoder_hidden_states"]
        mask = context["encoder_attention_mask"]
        conditioning_mask = context["conditioning_mask"]
        video_coords, audio_coords = context["video_coords"], context["audio_coords"]
        isolate = bool(context.get("isolate_modalities", False))
        do_cfg = bool(context.get("do_cfg", False))
        do_stg = bool(context.get("do_stg", False))
        video, audio = video_in, audio_in
        if do_cfg:
            video, audio = torch.cat([video, video]), torch.cat([audio, audio])
            timestep_in = torch.cat([timestep, timestep])
            video_text_in = torch.cat(
                [context["negative_encoder_hidden_states"], video_text]
            )
            audio_text_in = torch.cat(
                [context["negative_audio_encoder_hidden_states"], audio_text]
            )
            neg_mask = context["negative_encoder_attention_mask"]
            if neg_mask is None and mask is None:
                mask_in = None
            else:
                if neg_mask is None:
                    neg_mask = torch.ones_like(mask)
                if mask is None:
                    mask = torch.ones_like(neg_mask)
                mask_in = torch.cat([neg_mask, mask])
            cond_mask_in = torch.cat([conditioning_mask, conditioning_mask])
            video_coords_in = torch.cat([video_coords, video_coords])
            audio_coords_in = torch.cat([audio_coords, audio_coords])
        else:
            timestep_in = timestep
            video_text_in, audio_text_in = video_text, audio_text
            mask_in, cond_mask_in = mask, conditioning_mask
            video_coords_in, audio_coords_in = video_coords, audio_coords
        input_dtype = self.compute_dtype
        prediction_video, prediction_audio = self.denoisers["transformer"](
            hidden_states=video.to(input_dtype),
            audio_hidden_states=audio.to(input_dtype),
            encoder_hidden_states=video_text_in.to(input_dtype),
            audio_encoder_hidden_states=audio_text_in.to(input_dtype),
            timestep=timestep_in[:, None] * (1 - cond_mask_in),
            audio_timestep=timestep_in,
            sigma=timestep_in,
            audio_sigma=timestep_in,
            encoder_attention_mask=mask_in,
            audio_encoder_attention_mask=mask_in,
            num_frames=context["num_frames"],
            height=context["height"],
            width=context["width"],
            fps=context["fps"],
            audio_num_frames=context["audio_num_frames"],
            video_coords=video_coords_in,
            audio_coords=audio_coords_in,
            isolate_modalities=isolate,
            use_cross_timestep=True,
            return_dict=False,
        )
        prediction_video = prediction_video.float()
        prediction_audio = prediction_audio.float()
        if do_cfg:
            unconditioned_video, conditioned_video = prediction_video.chunk(2)
            unconditioned_audio, conditioned_audio = prediction_audio.chunk(2)
        else:
            unconditioned_video, conditioned_video = None, prediction_video
            unconditioned_audio, conditioned_audio = None, prediction_audio

        stg_video = stg_audio = None
        if do_stg:
            stg_video, stg_audio = self.denoisers["transformer"](
                hidden_states=video_in.to(input_dtype),
                audio_hidden_states=audio_in.to(input_dtype),
                encoder_hidden_states=video_text.to(input_dtype),
                audio_encoder_hidden_states=audio_text.to(input_dtype),
                timestep=timestep[:, None] * (1 - conditioning_mask),
                audio_timestep=timestep,
                sigma=timestep,
                audio_sigma=timestep,
                encoder_attention_mask=mask,
                audio_encoder_attention_mask=mask,
                num_frames=context["num_frames"],
                height=context["height"],
                width=context["width"],
                fps=context["fps"],
                audio_num_frames=context["audio_num_frames"],
                video_coords=video_coords,
                audio_coords=audio_coords,
                isolate_modalities=isolate,
                spatio_temporal_guidance_blocks=list(context["stg_blocks"]),
                use_cross_timestep=True,
                return_dict=False,
            )
            stg_video, stg_audio = stg_video.float(), stg_audio.float()

        rescale = float(context.get("guidance_rescale", 0.0))
        if do_cfg or do_stg:
            cfg_scale = float(context["guidance_scale"])
            audio_cfg_scale = float(context["audio_guidance_scale"])
            stg_scale = float(context.get("stg_scale", 0.0))
            if do_stg or rescale > 0:
                # Match LTX-2.3 X0Model + MultiModalGuider: conditioned tokens use sigma=0
                # so frame 0 remains clean and does not skew std_cond / std_guided rescaling.
                sigma_v = sigma.reshape(-1, 1, 1).float()
                token_sigma_v = (
                    sigma[:, None] * (1.0 - conditioning_mask.float())
                ).unsqueeze(-1)
                x0_cond = video_in.float() - token_sigma_v * conditioned_video
                x0_guided = x0_cond
                if do_cfg:
                    x0_uncond = video_in.float() - token_sigma_v * unconditioned_video
                    x0_guided = x0_guided + (cfg_scale - 1.0) * (x0_cond - x0_uncond)
                if do_stg:
                    x0_stg = video_in.float() - token_sigma_v * stg_video
                    x0_guided = x0_guided + stg_scale * (x0_cond - x0_stg)
                x0_guided = self._rescale_guidance(x0_guided, x0_cond, rescale)
                prediction_video = (video_in.float() - x0_guided) / sigma_v.clamp_min(1e-6)

                if context.get("audio_enabled", False):
                    sigma_a = sigma.reshape(-1, 1, 1).float()
                    ax0_cond = audio_in.float() - sigma_a * conditioned_audio
                    ax0_guided = ax0_cond
                    if do_cfg:
                        ax0_uncond = audio_in.float() - sigma_a * unconditioned_audio
                        ax0_guided = ax0_guided + (audio_cfg_scale - 1.0) * (
                            ax0_cond - ax0_uncond
                        )
                    if do_stg:
                        ax0_stg = audio_in.float() - sigma_a * stg_audio
                        ax0_guided = ax0_guided + stg_scale * (ax0_cond - ax0_stg)
                    ax0_guided = self._rescale_guidance(ax0_guided, ax0_cond, rescale)
                    prediction_audio = (
                        audio_in.float() - ax0_guided
                    ) / sigma_a.clamp_min(1e-6)
                else:
                    prediction_audio = conditioned_audio
            else:
                prediction_video = unconditioned_video + cfg_scale * (
                    conditioned_video - unconditioned_video
                )
                prediction_audio = (
                    unconditioned_audio
                    + audio_cfg_scale * (conditioned_audio - unconditioned_audio)
                    if context.get("audio_enabled", False)
                    else conditioned_audio
                )
        if not context.get("audio_enabled", False):
            prediction_audio = prediction_audio.detach()
        return torch.cat(
            [prediction_video.flatten(1), prediction_audio.flatten(1)],
            dim=1,
        )

    def reduce_flow_error(self, error, prepared):
        video, audio = self.split_state(error, prepared)
        mask_video, _ = self.split_state(prepared.loss_mask, prepared)
        video_loss = (video * mask_video).sum() / mask_video.sum().clamp_min(1)
        if not self.config.get("audio_loss", False):
            return video_loss
        return video_loss + audio.mean()

    def _unpack_video(self, latents, prepared):
        video, _ = self.split_state(self.project(latents, prepared), prepared)
        c = prepared.conditions
        pipe = self.pipeline
        return pipe._unpack_latents(
            video,
            c["num_frames"],
            c["height"],
            c["width"],
            pipe.transformer_spatial_patch_size,
            pipe.transformer_temporal_patch_size,
        )

    @torch.no_grad()
    def decode(self, latents, prepared):
        pipe = self.pipeline
        video = self._unpack_video(latents, prepared)
        timestep = (
            torch.zeros((video.shape[0],), device=self.device, dtype=pipe.vae.dtype)
            if pipe.vae.config.timestep_conditioning
            else None
        )
        video = pipe._denormalize_latents(
            video,
            pipe.vae.latents_mean,
            pipe.vae.latents_std,
            pipe.vae.config.scaling_factor,
        )
        return rgb_video(
            pipe.vae.decode(video.to(pipe.vae.dtype), timestep, return_dict=False)[0]
        )
