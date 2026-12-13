from __future__ import annotations
import json
from pathlib import Path


def native_to_diffusers_key(key):
    """LTX-2.3's lossless upstream transformer parameter renaming."""
    replacements = {
        "patchify_proj": "proj_in",
        "audio_patchify_proj": "audio_proj_in",
        "av_ca_video_scale_shift_adaln_single": "av_cross_attn_video_scale_shift",
        "av_ca_a2v_gate_adaln_single": "av_cross_attn_video_a2v_gate",
        "av_ca_audio_scale_shift_adaln_single": "av_cross_attn_audio_scale_shift",
        "av_ca_v2a_gate_adaln_single": "av_cross_attn_audio_v2a_gate",
        "scale_shift_table_a2v_ca_video": "video_a2v_cross_attn_scale_shift_table",
        "scale_shift_table_a2v_ca_audio": "audio_a2v_cross_attn_scale_shift_table",
        "q_norm": "norm_q", "k_norm": "norm_k",
        "audio_prompt_adaln_single": "audio_prompt_adaln",
        "prompt_adaln_single": "prompt_adaln",
    }
    for original, converted in replacements.items():
        key = key.replace(original, converted)
    if key.startswith("adaln_single."):
        key = key.replace("adaln_single.", "time_embed.", 1)
    if key.startswith("audio_adaln_single."):
        key = key.replace("audio_adaln_single.", "audio_time_embed.", 1)
    return key


def base_weight_map(model_path):
    path = Path(model_path)
    folder = path / "transformer" if (path / "transformer").is_dir() else path
    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())
    return folder, index["weight_map"]


def _load_sharded_diffusers_weights(source, names):
    from safetensors.torch import load_file

    folder, mapping = base_weight_map(source)
    if set(names) != set(mapping):
        raise ValueError("release does not match the native transformer keys")
    weights = {}
    for filename in sorted(set(mapping.values())):
        for key, tensor in load_file(str(folder / filename), device="cpu").items():
            weights[names[key]] = tensor
    return weights


def apply_lora_adapter(weights, lora_path, names):
    """Merge a VideoGym-exported Diffusers LTX-2.3 LoRA adapter in-memory."""
    from safetensors.torch import load_file

    source = Path(lora_path)
    metadata = json.loads((source / "adapter_config.json").read_text())
    if metadata.get("model") != "ltx-2.3" or metadata.get("tuning") != "lora":
        raise ValueError("LoRA adapter must target ltx-2.3 with tuning='lora'")
    if metadata.get("format", "safetensors") != "safetensors":
        raise ValueError("unsupported LoRA adapter weight format")
    cfg = metadata.get("config") or {}
    rank = int(cfg.get("lora_rank", 16))
    if rank < 1:
        raise ValueError("LoRA rank must be positive")
    scale = float(cfg.get("lora_alpha", rank)) / float(rank)
    raw = load_file(str(source / "trainable_weights.safetensors"), device="cpu")
    pairs = {}
    seen_adapter_name = None
    for key, tensor in raw.items():
        clean = key
        if clean.startswith("denoisers.transformer."):
            clean = clean[len("denoisers.transformer.") :]
        elif clean.startswith("denoisers."):
            raise ValueError(f"unsupported denoiser in LoRA adapter: {key}")
        for kind in ("A", "B"):
            marker = f".lora_{kind}."
            if marker in clean and clean.endswith(".weight"):
                module_path, rest = clean.split(marker, 1)
                adapter_name = rest[: -len(".weight")]
                if not adapter_name or "." in adapter_name:
                    raise ValueError(f"unexpected LoRA weight key: {key}")
                if seen_adapter_name is None:
                    seen_adapter_name = adapter_name
                elif adapter_name != seen_adapter_name:
                    raise ValueError(
                        f"LoRA adapter file mixes multiple adapter names: "
                        f"{seen_adapter_name!r} and {adapter_name!r}"
                    )
                entry = pairs.setdefault(f"{module_path}.weight", {})
                if kind in entry:
                    raise ValueError(
                        f"duplicate LoRA {kind} tensor for {module_path}.weight"
                    )
                entry[kind] = tensor
                break
        else:
            raise ValueError(f"unexpected non-LoRA parameter in adapter: {key}")
    if not pairs:
        raise ValueError("LoRA adapter contains no weights")
    for diffusers_key, tensors in pairs.items():
        if set(tensors) != {"A", "B"}:
            raise ValueError(f"incomplete LoRA pair for {diffusers_key}")
        native_key = names.get(diffusers_key)
        if native_key is None or native_key not in weights:
            raise ValueError(f"LoRA target not found in native transformer: {diffusers_key}")
        base, lora_a, lora_b = weights[native_key], tensors["A"], tensors["B"]
        if (
            base.ndim != 2
            or lora_a.ndim != 2
            or lora_b.ndim != 2
            or lora_a.shape[0] != rank
            or lora_b.shape[1] != rank
            or (lora_b.shape[0], lora_a.shape[1]) != tuple(base.shape)
        ):
            raise ValueError(f"LoRA shape mismatch for {diffusers_key}")
        delta = (lora_b.float() @ lora_a.float()) * scale
        weights[native_key] = (base.float() + delta).to(base.dtype)
    return weights


def load_transformer_weights(model_path, checkpoint, transformer, lora=None):
    from safetensors.torch import load_file

    native_keys = set(transformer.state_dict())
    names = {native_to_diffusers_key(key): key for key in native_keys}
    if checkpoint is not None:
        source = Path(checkpoint)
        if source.is_dir():
            weights = _load_sharded_diffusers_weights(source, names)
        else:
            raw = load_file(str(source), device="cpu")
            if set(raw) == native_keys:
                weights = raw
            elif set(raw) == set(names):
                weights = {names[key]: tensor for key, tensor in raw.items()}
            else:
                raise ValueError("checkpoint does not match the native transformer keys")
    else:
        weights = _load_sharded_diffusers_weights(model_path, names)
    if lora is not None:
        apply_lora_adapter(weights, lora, names)
    return weights


def native_options(config):
    """Translate the LTX-2.3 config without renaming checkpoint tensors."""
    from ltx_core.model.transformer.model import LTXModelType
    from ltx_core.model.transformer.rope import LTXRopeType

    if config.get("_class_name") != "LTX2VideoTransformer3DModel" or config.get(
        "use_prompt_embeddings"
    ):
        raise ValueError(
            "expected the per-modality projected LTX-2.3 transformer config"
        )
    return dict(
        model_type=LTXModelType.AudioVideo,
        num_attention_heads=config["num_attention_heads"],
        attention_head_dim=config["attention_head_dim"],
        in_channels=config["in_channels"],
        out_channels=config["out_channels"],
        num_layers=config["num_layers"],
        cross_attention_dim=config["cross_attention_dim"],
        norm_eps=config["norm_eps"],
        positional_embedding_theta=config["rope_theta"],
        positional_embedding_max_pos=[
            config["pos_embed_max_pos"],
            config["base_height"],
            config["base_width"],
        ],
        timestep_scale_multiplier=config["timestep_scale_multiplier"],
        use_middle_indices_grid=True,
        audio_num_attention_heads=config["audio_num_attention_heads"],
        audio_attention_head_dim=config["audio_attention_head_dim"],
        audio_in_channels=config["audio_in_channels"],
        audio_out_channels=config["audio_out_channels"],
        audio_cross_attention_dim=config["audio_cross_attention_dim"],
        audio_positional_embedding_max_pos=[config["audio_pos_embed_max_pos"]],
        av_ca_timestep_scale_multiplier=config["cross_attn_timestep_scale_multiplier"],
        rope_type=LTXRopeType(config["rope_type"]),
        double_precision_rope=config["rope_double_precision"],
        apply_gated_attention=config["gated_attn"],
        cross_attention_adaln=config["cross_attn_mod"],
        use_prompt_adaln_single=config.get("use_prompt_adaln_single", True),
        ff_bias=config.get("ff_bias", True),
        audio_ff_bias=config.get("audio_ff_bias", True),
    )


def build_meta_transformer(model_path):
    import torch
    from ltx_core.model.transformer.model import LTXModel

    config = json.loads((Path(model_path) / "transformer/config.json").read_text())
    with torch.device("meta"):
        return LTXModel(**native_options(config))
