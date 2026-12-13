"""Release registry and prompt budget contracts for Wan2.2 / VBVR-Pro inference."""

import unittest

from inference.backends.wan.model import MODEL_RELEASES
from inference.backends.wan.weights import RELEASES


class WanReleaseContractTests(unittest.TestCase):
    def test_vbvr_pro_releases_include_5b_sft_and_rlvr(self):
        self.assertEqual(RELEASES["5b"], "Video-Reason/VBVR-Pro-Wan2.2-TI2V-5B")
        self.assertEqual(RELEASES["5b-rlvr"], "Video-Reason/VBVR-Pro-Wan2.2-TI2V-5B-RLVR")
        self.assertEqual(RELEASES["a14b"], "Video-Reason/VBVR-Pro-Wan2.2-I2V-A14B")
        for key in ("5b", "5b-rlvr", "a14b", "5b-base", "a14b-base"):
            self.assertIn(key, MODEL_RELEASES)


if __name__ == "__main__":
    unittest.main()
