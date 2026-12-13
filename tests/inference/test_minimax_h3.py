"""Unit tests for MiniMax-H3 FL2VA frame planning and delivery resampling."""

import unittest

try:
    import numpy as np
    from inference.backends.minimax_h3.__main__ import (
        H3_FRAMES_PER_CHUNK,
        H3_LATENTS_PER_CHUNK,
        H3_MAX_NATIVE_FRAMES,
        H3_MIN_NATIVE_FRAMES,
        deliver_h3_frames,
        plan_h3_frames,
    )
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "requires numpy and PIL")
class MiniMaxH3DeliveryTests(unittest.TestCase):
    def test_plan_h3_frames_respects_17n_plus_5_and_duration_bounds(self):
        for target in (13, 25, 41, 81, 105, 157, 230, 289, 469):
            native = plan_h3_frames(target, 16.0)
            self.assertGreaterEqual(native, H3_MIN_NATIVE_FRAMES)
            self.assertLessEqual(native, H3_MAX_NATIVE_FRAMES)
            self.assertEqual(native % H3_FRAMES_PER_CHUNK, H3_LATENTS_PER_CHUNK)
        self.assertEqual(plan_h3_frames(41, 16.0), 124)
        self.assertEqual(plan_h3_frames(100, 16.0), 158)
        self.assertEqual(plan_h3_frames(469, 16.0), 345)

    def test_deliver_h3_frames_preserves_endpoints_and_resizes_to_512(self):
        raw = np.stack([np.full((64, 64, 3), i, dtype=np.uint8) for i in range(124)])
        out = deliver_h3_frames(raw, target_frames=41, width=32, height=32)
        self.assertEqual(out.shape, (41, 32, 32, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0, 0, 0]), 0)
        self.assertEqual(int(out[-1, 0, 0, 0]), 123)


if __name__ == "__main__":
    unittest.main()
