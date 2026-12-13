"""Tests for deterministic per-record seed retry in data.generate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.common.base import AbstractPuzzleGenerator
from data.generate import _generate_worker, _is_retryable_sampling_error
from data.registry import TASK_SPECS


class _StubFlakyGenerator(AbstractPuzzleGenerator):
    def __init__(self, output_dir, seed=None):
        super().__init__(output_dir)
        self.seed = seed

    def create_puzzle(self):
        if self.seed == 100:
            (self.output_dir / "stale.txt").write_text("stale", encoding="utf-8")
            raise RuntimeError("Failed to generate stub puzzle.")
        if self.seed == 200:
            raise RuntimeError("unexpected decoder failure")
        return {
            "id": f"stub-{self.seed}",
            "ti2v_prompt": (
                "Input Image: A square white canvas.\n"
                "Rule: Locate the center of the canvas.\n"
                "Required Output: Draw a circle in the center."
            ),
            "answer": "A",
        }


class GenerateSeedRetryTests(unittest.TestCase):
    def test_retryable_error_classification(self):
        self.assertTrue(_is_retryable_sampling_error(RuntimeError("Failed to generate angle trisection puzzle.")))
        self.assertTrue(_is_retryable_sampling_error(RuntimeError("unable to sample a valid domino network layout")))
        self.assertTrue(_is_retryable_sampling_error(ValueError("foo: rendered text bounding boxes overlap: []")))
        self.assertFalse(_is_retryable_sampling_error(RuntimeError("unexpected decoder failure")))
        self.assertFalse(_is_retryable_sampling_error(TypeError("bad kwarg")))

    def test_worker_retries_with_collision_free_stride_and_cleans_output_dir(self):
        spec = TASK_SPECS["midpoint"]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "record_00000"
            job = {
                "spec": spec,
                "output_dir": out_dir,
                "count": 1,
                "kwargs": {"seed": 100, "video": False, "video_fps": 16},
                "split": "train",
                "record_index": 0,
                "max_seed_retries": 3,
                "seed_stride": 10,
            }
            with (
                patch("data.generate.load_generator_class", return_value=_StubFlakyGenerator),
                patch("data.generate._annotate_task_record", side_effect=lambda rec, *_a, **_kw: rec),
            ):
                result = _generate_worker(job)
            self.assertEqual(result["seed"], 110)
            self.assertFalse((out_dir / "stale.txt").exists())
            self.assertTrue((out_dir / "data.json").exists())

    def test_worker_does_not_retry_non_sampling_runtime_error(self):
        spec = TASK_SPECS["midpoint"]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "record_00000"
            job = {
                "spec": spec,
                "output_dir": out_dir,
                "count": 1,
                "kwargs": {"seed": 200, "video": False, "video_fps": 16},
                "split": "train",
                "record_index": 0,
                "max_seed_retries": 3,
                "seed_stride": 10,
            }
            with patch("data.generate.load_generator_class", return_value=_StubFlakyGenerator):
                with self.assertRaisesRegex(RuntimeError, "unexpected decoder failure"):
                    _generate_worker(job)


if __name__ == "__main__":
    unittest.main()
