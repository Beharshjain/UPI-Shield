"""Unit tests for ELA + forensic features (src/features_ela.py,
src/forensics.py).

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features_ela import ela_image, ela_stats  # noqa: E402
from src.forensics import block_score, dct_hf_ratio, forensic_features  # noqa: E402
from src.generate_data import render_base, random_payment  # noqa: E402
import random


def _sample_receipt():
    rng = random.Random(7)
    pay = random_payment(rng)
    img, _ = render_base(pay, rng, "A")
    return img


class TestEla(unittest.TestCase):
    def test_ela_same_size(self):
        img = _sample_receipt()
        self.assertEqual(ela_image(img).size, img.size)

    def test_ela_stats_keys(self):
        stats = ela_stats(_sample_receipt())
        for k in ["ela_mean", "ela_std", "ela_p95", "ela_max", "ela_frac_high"]:
            self.assertIn(k, stats)
            self.assertTrue(np.isfinite(stats[k]))

    def test_noisy_paste_raises_ela(self):
        """ELA lights up when a *textured* region is pasted in.
        Flat-colour pastes do NOT raise ELA much — a clean PNG and a
        flat-colour edit both compress almost identically at q90 —
        which is a real limitation of ELA on flat synthetic receipts
        (see README). This test pins the behaviour ELA does have."""
        import io
        import numpy as np
        from PIL import Image
        img = _sample_receipt()
        noise = (np.random.RandomState(0).rand(60, 120, 3) * 255).astype("uint8")
        pasted = img.copy()
        pasted.paste(Image.fromarray(noise), (120, 400))
        self.assertGreater(ela_stats(pasted)["ela_mean"],
                           ela_stats(img)["ela_mean"])

    def test_forensic_feature_vector(self):
        feats = forensic_features(_sample_receipt())
        self.assertEqual(len(feats), 10)
        self.assertTrue(all(np.isfinite(v) for v in feats.values()))

    def test_block_score_finite(self):
        grey = np.asarray(_sample_receipt().convert("L"), dtype=np.float32)
        self.assertTrue(np.isfinite(block_score(grey)))

    def test_dct_ratio_in_range(self):
        r = dct_hf_ratio(_sample_receipt())
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)


if __name__ == "__main__":
    unittest.main()
