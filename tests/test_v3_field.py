"""Unit tests for the v3 field-local / within-image-consistency
approach (src/field_features.py, src/naming.py fallback fix,
template E).

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.field_features import (  # noqa: E402
    BASE_FEATURES, FIELDS, consistency_vector, field_crop_array,
    unsupervised_outlier)
from src.generate_data import random_payment, render_base  # noqa: E402
from src.naming import name_tamper  # noqa: E402


def _fake_per_field(ela_means):
    """per_field dicts with only ela_mean varying (rest constant)."""
    pf = {}
    for f, e in ela_means.items():
        pf[f] = {k: 10.0 for k in BASE_FEATURES}
        pf[f]["ela_mean"] = e
        pf[f]["box_h"] = 20.0
        pf[f]["box_w"] = 100.0
    return pf


class TestConsistencyIsLayoutInvariant(unittest.TestCase):
    def test_global_ela_shift_changes_nothing(self):
        # The v2 killer: a new layout shifts EVERY field's ELA by
        # the same amount (D genuine ELA mean 9.0 vs 5.4-6.1 on
        # A/B/C). A consistency vector built only from deviations
        # from the receipt median must be identical before/after.
        base = _fake_per_field({"amount": 12.0, "utr": 11.0, "date": 10.0,
                                "name": 11.0, "method": 10.0})
        shifted = _fake_per_field({"amount": 17.0, "utr": 16.0, "date": 15.0,
                                   "name": 16.0, "method": 15.0})
        v1, _ = consistency_vector(base)
        v2, _ = consistency_vector(shifted)
        np.testing.assert_allclose(v1, v2)

    def test_one_outlier_field_shows_up(self):
        pf = _fake_per_field({"amount": 12.0, "utr": 11.0, "date": 10.0,
                              "name": 11.0, "method": 40.0})
        scales = {(f, feat): (0.0, 1.0)
                  for f in FIELDS for feat in BASE_FEATURES}
        score, field_scores = unsupervised_outlier(pf, scales)
        self.assertEqual(max(field_scores, key=field_scores.get), "method")
        self.assertGreater(score, field_scores["amount"])


class TestFieldCrop(unittest.TestCase):
    def test_crop_shape_and_range(self):
        img = Image.new("RGB", (360, 640), (255, 255, 255))
        ela = np.zeros((640, 360), dtype=np.float32)
        arr = field_crop_array(img, ela, (50, 100, 200, 130))
        self.assertEqual(arr.shape, (64, 256, 2))
        self.assertTrue((arr >= 0).all() and (arr <= 1).all())

    def test_background_normalised_to_white(self):
        # A cream background (template D) must become white, so the
        # crop cannot leak the layout via its background colour.
        img = Image.new("RGB", (360, 640), (250, 247, 240))
        ela = np.zeros((640, 360), dtype=np.float32)
        arr = field_crop_array(img, ela, (50, 100, 200, 130))
        corner = arr[0, 0, 0]
        self.assertAlmostEqual(float(corner), 1.0, places=2)

    def test_font_size_preserved_not_rescaled(self):
        # A tall (large-font) crop and a short (small-font) crop
        # must keep different ink heights on the canvas — resizing
        # every crop to a fixed height would erase the size signal
        # an easy tamper relies on.
        img = Image.new("RGB", (360, 640), (255, 255, 255))
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        d.rectangle([50, 100, 200, 140], fill=(0, 0, 0))
        d.rectangle([50, 200, 200, 218], fill=(0, 0, 0))
        ela = np.zeros((640, 360), dtype=np.float32)
        tall = field_crop_array(img, ela, (50, 100, 200, 140))
        short = field_crop_array(img, ela, (50, 200, 200, 218))
        ink_tall = (tall[:, :, 0] < 0.5).sum(axis=0).max()
        ink_short = (short[:, :, 0] < 0.5).sum(axis=0).max()
        self.assertGreater(ink_tall, ink_short)


class TestNamingNeverGenuine(unittest.TestCase):
    def test_amount_rule_fires_with_zero_amount_confidence(self):
        # Regression test (Dec 2026): Tesseract reports confidence
        # 0.0 for the amount token in ~18% of images (the ₹ glyph),
        # and <60 in 85% — gating the amount-vs-words rule on the
        # amount token's confidence blocked it even when the value
        # was read correctly. The rule is gated on WORDS confidence
        # only (reliable: mean 93.6, never <60).
        from src.naming import name_tamper_v3
        fields = {"utr": "123456789012", "amount": "1,982.00",
                  "words": "Rupees One Thousand Nine Hundred Eighty Nine Only",
                  "date": "28 May 2026", "time": "15:19",
                  "upi_id": "test@okbank"}
        word_boxes = [
            {"text": "¥1,982.00", "x": 100, "y": 200, "w": 120, "h": 30,
             "conf": 0.0},
            {"text": "Rupees", "x": 100, "y": 250, "w": 50, "h": 14,
             "conf": 95.0},
            {"text": "One", "x": 155, "y": 250, "w": 25, "h": 14,
             "conf": 94.0},
            {"text": "Thousand", "x": 185, "y": 250, "w": 55, "h": 14,
             "conf": 93.0},
            {"text": "Nine", "x": 245, "y": 250, "w": 30, "h": 14,
             "conf": 92.0},
            {"text": "Hundred", "x": 280, "y": 250, "w": 50, "h": 14,
             "conf": 93.0},
            {"text": "Eighty", "x": 335, "y": 250, "w": 40, "h": 14,
             "conf": 94.0},
            {"text": "Nine", "x": 380, "y": 250, "w": 30, "h": 14,
             "conf": 92.0},
            {"text": "Only", "x": 415, "y": 250, "w": 30, "h": 14,
             "conf": 95.0},
        ]
        name, method = name_tamper_v3(fields, word_boxes, "amount", 0.1,
                                      "amount", fused_score=0.9)
        self.assertEqual(name, "amount_changed")
        self.assertEqual(method, "rule:amount-words")

    def test_head_genuine_falls_back_to_tamper_type(self):
        img = Image.new("RGB", (360, 640), (255, 255, 255))
        fields = {"utr": "123456789012", "amount": "₹721.00",
                  "words": "Rupees Seven Hundred Twenty One Only",
                  "date": "07 Feb 2025", "time": "04:39",
                  "upi_id": "test@okbank"}
        from src.rules import run_rule_checks
        checks, _ = run_rule_checks(fields)
        # Head argmax is "genuine" with everything else tied.
        probs = np.array([0.9, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02])
        name, method, ev = name_tamper(
            img, fields, checks, probs,
            ["genuine", "amount_changed", "utr_changed", "name_changed",
             "date_changed", "pasted_block", "recompressed"],
            word_boxes=[], heatmap=None)
        self.assertNotEqual(name, "genuine")
        self.assertIn(name, ["amount_changed", "utr_changed",
                             "name_changed", "date_changed",
                             "pasted_block", "recompressed"])
        self.assertTrue(ev.get("head_was_genuine"))


class TestLayoutE(unittest.TestCase):
    def test_E_renders_amount_last(self):
        rng = random.Random(11)
        pay = random_payment(rng)
        img, boxes = render_base(pay, rng, "E")
        self.assertEqual(img.size, (360, 640))
        # Amount sits at the bottom in E (y > 500); in A-D it is
        # at the top/middle (y < 300).
        self.assertGreater(boxes["amount"][1], 500)
        self.assertIn("utr", boxes)
        self.assertIn("date", boxes)

    def test_E_differs_from_D(self):
        rng = random.Random(12)
        pay = random_payment(rng)
        img_e, _ = render_base(pay, rng, "E")
        img_d, _ = render_base(pay, rng, "D")
        diff = np.abs(np.asarray(img_e, dtype=float)
                      - np.asarray(img_d, dtype=float)).mean()
        self.assertGreater(diff, 5.0)

    def test_E_unknown_template_raises(self):
        rng = random.Random(13)
        pay = random_payment(rng)
        with self.assertRaises(ValueError):
            render_base(pay, rng, "Z")


if __name__ == "__main__":
    unittest.main()
