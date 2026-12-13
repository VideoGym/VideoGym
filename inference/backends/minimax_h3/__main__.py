"""Generate pass@1 rollouts with open-weights MiniMax-H3 (FL2VA Diffusers workflow)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from inference.data.inputs import load_inputs
from inference.data.outputs import pending_inputs, valid_video
from inference.data.timing import resolve_timing

H3_NATIVE_FPS = 24.0
H3_FRAMES_PER_CHUNK = 17
H3_LATENTS_PER_CHUNK = 5
H3_MIN_NATIVE_FRAMES = 124  # 17 * 7 + 5 = 5.17s (min_duration=5.0s at 24 FPS)
H3_MAX_NATIVE_FRAMES = 345  # 17 * 20 + 5 = 14.375s (max_duration=15.0s at 24 FPS)


def align_h3_frames(num_frames: int) -> int:
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    rem = (num_frames - H3_LATENTS_PER_CHUNK) % H3_FRAMES_PER_CHUNK
    return num_frames if rem == 0 else num_frames + (H3_FRAMES_PER_CHUNK - rem)


def plan_h3_frames(target_frames: int, target_fps: float = 16.0) -> int:
    """Map target 16 FPS frame count to MiniMax-H3's valid 17*n+5 bucket in [124, 345]."""
    if type(target_frames) is not int or target_frames < 1:
        raise ValueError("target_frames must be a positive integer")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be finite and positive")
    display = math.ceil(target_frames * H3_NATIVE_FPS / target_fps)
    aligned = align_h3_frames(max(H3_MIN_NATIVE_FRAMES, display))
    return min(H3_MAX_NATIVE_FRAMES, aligned)


def deliver_h3_frames(
    generated: np.ndarray,
    target_frames: int,
    *,
    width: int = 512,
    height: int = 512,
) -> np.ndarray:
    """Uniformly resample full generated 24 FPS clip to target frame count and 512x512 RGB."""
    arr = np.asarray(generated)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"expected THWC RGB video array, got {arr.shape}")
    if arr.dtype != np.uint8:
        if not np.isfinite(arr).all():
            raise RuntimeError("MiniMax-H3 decoder returned non-finite pixels")
        if arr.max() <= 1.0 + 1e-3 and arr.min() >= -1e-3:
            arr = (arr.clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            arr = arr.clip(0.0, 255.0).round().astype(np.uint8)
    indices = np.rint(np.linspace(0, arr.shape[0] - 1, target_frames)).astype(int)
    sampled = arr[indices]
    if sampled.shape[1:3] == (height, width):
        return sampled.copy()
    resized = [
        np.asarray(
            Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        for frame in sampled
    ]
    return np.stack(resized)


def _extract_video_array(output) -> np.ndarray:
    videos = getattr(output, "videos", None)
    if videos is None and isinstance(output, dict):
        videos = output.get("videos")
    if videos is None:
        raise RuntimeError("MiniMax-H3 pipeline returned no 'videos' output")
    if isinstance(videos, np.ndarray):
        return videos[0] if videos.ndim == 5 else videos
    clip = videos[0] if isinstance(videos, list) and videos and isinstance(videos[0], (list, np.ndarray)) else videos
    if isinstance(clip, list):
        return np.stack([np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in clip])
    arr = np.asarray(clip)
    return arr[0] if arr.ndim == 5 else arr


class _ImageOnlyQwen3VLProcessor:
    """FL2VA processor adapter using AutoImageProcessor when torchvision is absent."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.video_token_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")

    def create_mm_token_type_ids(self, input_ids: list) -> list[list[int]]:
        out: list[list[int]] = []
        for seq in input_ids:
            arr = np.asarray(seq if isinstance(seq, list) else seq.tolist())
            types = np.zeros_like(arr)
            types[arr == self.image_token_id] = 1
            types[arr == self.video_token_id] = 2
            out.append(types.tolist())
        return out


def _offload_all_other_components(hooks, model_id, model, execution_device):
    """Keep only the active FL2VA component on GPU so long clips never OOM."""
    return list(hooks)


def _ensure_fl2va_processor(pipe, model_path: str, local_files_only: bool) -> None:
    if getattr(pipe, "processor", None) is not None:
        return
    from transformers import AutoImageProcessor

    image_processor = AutoImageProcessor.from_pretrained(
        model_path, subfolder="processor", local_files_only=local_files_only
    )
    pipe.update_components(
        processor=_ImageOnlyQwen3VLProcessor(image_processor, pipe.tokenizer)
    )


def run(args):
    import torch
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.components_manager import ComponentsManager
    from data.common.video_encoding import encode_rgb_frames_to_webm

    _, timings = resolve_timing(
        args.inputs, frames=args.frames, reference_timing=args.reference_timing
    )
    rows = load_inputs(args.inputs, args.shard_index, args.shards, args.limit)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise ValueError("MiniMax-H3 generation requires CUDA")
    output_dir = Path(args.output_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = pending_inputs(output_dir, rows, timings)
    if pending:
        model_path = str(Path(args.model_path).resolve())
        local_files_only = bool(args.local_files_only)
        cm = ComponentsManager() if args.offload == "model" else None
        pipe = ModularPipeline.from_pretrained(
            model_path,
            workflow="fl2va",
            components_manager=cm,
            local_files_only=local_files_only,
        )
        pipe.load_components(
            names=[name for name in pipe.component_names if name != "processor"],
            dtype=torch.bfloat16,
            local_files_only=local_files_only,
        )
        try:
            pipe.load_components(names=["processor"], local_files_only=local_files_only)
        except (ImportError, ValueError):
            pass
        _ensure_fl2va_processor(pipe, model_path, local_files_only)
        if cm is not None:
            cm.enable_auto_cpu_offload(
                device=args.device, offload_strategy=_offload_all_other_components
            )
        else:
            pipe.to(args.device)
        with torch.inference_mode():
            for index, row in enumerate(pending):
                started = time.perf_counter()
                with Image.open(row["image"]) as source:
                    image = source.convert("RGB")
                delivery = timings[row["id"]]
                native_frames = plan_h3_frames(delivery["frames"], float(delivery["fps"]))
                generator = torch.Generator(device=args.device).manual_seed(args.seed)
                result = pipe(
                    prompt=row["prompt"],
                    image=image,
                    num_frames=native_frames,
                    num_inference_steps=args.steps,
                    generator=generator,
                    output_type="np",
                )
                frames = deliver_h3_frames(
                    _extract_video_array(result),
                    delivery["frames"],
                    width=512,
                    height=512,
                )
                destination = output_dir / row["id"] / "prediction.webm"
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name("prediction.partial.webm")
                encode_rgb_frames_to_webm(
                    list(frames),
                    temporary,
                    fps=int(delivery["fps"]),
                    extra_args=["-threads", "1"],
                )
                if not valid_video(temporary, delivery["frames"]):
                    raise RuntimeError("encoded candidate did not decode completely")
                temporary.replace(destination)
                elapsed = time.perf_counter() - started
                print(
                    json.dumps(
                        {
                            "phase": "inference",
                            "id": row["id"],
                            "native_frames": native_frames,
                            "target_frames": delivery["frames"],
                            "completed": index + 1,
                            "total": len(pending),
                            "elapsed_seconds": round(elapsed, 2),
                        }
                    ),
                    flush=True,
                )
    return {
        "status": "complete",
        "shards": args.shards,
        "shard_index": args.shard_index,
        "samples": len(rows),
        "new_samples": len(pending),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--frames", type=int, help="Fixed Length frame count at 16 FPS")
    timing.add_argument(
        "--reference-timing", type=Path, help="Reference Length timing-only JSONL sidecar"
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offload", choices=("model", "none"), default="model")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
