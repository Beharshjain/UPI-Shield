"""Unit tests for the v3.1 real-GPay guard (Dec 2026).

The failure: a real dark-mode Google Pay receipt (genuine) was called
"Likely Tampered" at fused 0.85. Measured causes:
  1. OCR located only 1 of 5 fields on the primary pass (UTR only).
  2. The within-image consistency score compared that single field
     against its own median and returned 1.777, driving the fusion.
  3. The naming fallback called it "recompressed" with no evidence.

The fixes under test:
  * consistency scores are forced to 0 with <3 fields located,
  * the layout guard forces Uncertain (never a confident verdict)
    when the primary OCR pass locates <3 fields or no amount,
  * the naming fallback returns "unknown" / insufficient-evidence
    when <3 fields were found instead of "recompressed",
  * the word-box merge must not invent duplicates (a negative x
    negative overlap bug scrambled the word list).

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.field_features import (  # noqa: E402
    BASE_FEATURES, FIELDS, unsupervised_outlier)
from src.naming import name_tamper_v3  # noqa: E402
from src.ocr import _merge_word_boxes  # noqa: E402
from src.predict import predict_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _fake_per_field(ela_means):
    pf = {}
    for f, e in ela_means.items():
        pf[f] = {k: 10.0 for k in BASE_FEATURES}
        pf[f]["ela_mean"] = e
        pf[f]["box_h"] = 20.0
        pf[f]["box_w"] = 100.0
    return pf


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class TestConsistencyGate(unittest.TestCase):
    def test_single_field_scores_zero(self):
        # One field has nothing to compare against: its deviation
        # from its own median is 0 by construction, so standardising
        # that 0 against train scales must not produce a score.
        pf = _fake_per_field({"utr": 11.0})
        scales = {(f, feat): (0.0, 1.0)
                  for f in FIELDS for feat in BASE_FEATURES}
        score, field_scores = unsupervised_outlier(pf, scales)
        self.assertEqual(score, 0.0)
        self.assertTrue(all(v == 0.0 for v in field_scores.values()))

    def test_two_fields_still_scores(self):
        pf = _fake_per_field({"utr": 11.0, "date": 40.0})
        scales = {(f, feat): (0.0, 1.0)
                  for f in FIELDS for feat in BASE_FEATURES}
        score, field_scores = unsupervised_outlier(pf, scales)
        self.assertGreater(score, 0.0)


class TestLayoutGuard(unittest.TestCase):
    def _dark_image_with_text(self, lines):
        img = Image.new("RGB", (610, 400), (18, 18, 18))
        d = ImageDraw.Draw(img)
        y = 60
        for line in lines:
            d.text((60, y), line, font=_font(40), fill=(255, 255, 255))
            y += 70
        return img

    def test_single_field_receipt_is_uncertain_not_tampered(self):
        # A dark image with only a UTR line: OCR locates 1 field,
        # so the consistency score must contribute nothing and the
        # guard must force Uncertain — never a Tampered verdict
        # from a single field.
        img = self._dark_image_with_text(["987654321098"])
        r = predict_image(img)
        self.assertEqual(r["verdict"], "Uncertain — manual check")
        self.assertTrue(r["layout_guard"]["triggered"])
        self.assertEqual(r["consistency_rf_score"], 0.0)
        self.assertEqual(r["consistency_un_score"], 0.0)
        self.assertTrue(r["consistency_disabled"])
        self.assertEqual(r["tamper_type"], "unknown")
        self.assertEqual(r["tamper_naming_method"],
                         "guard:insufficient-evidence")

    def test_guard_does_not_fire_on_synthetic_sample(self):
        # Regression guard: the v3 demo samples must keep their
        # verdicts — the guard must not fire on a recognised
        # synthetic layout.
        img = Image.open(
            ROOT / "samples" / "genuine_D_unseen_layout.png").convert("RGB")
        r = predict_image(img)
        self.assertFalse(r["layout_guard"]["triggered"])
        self.assertEqual(r["verdict"], "Likely Genuine")


class TestNamingInsufficientEvidence(unittest.TestCase):
    # Fields with no rule violations, so naming reaches the global
    # fallback instead of a rule firing first (an empty fields dict
    # fails the date rule by itself — "no date found" — which is a
    # separate, pre-existing behaviour, not the fallback).
    CLEAN_FIELDS = {"utr": "123456789012", "amount": "100.00",
                    "words": "Rupees One Hundred Only",
                    "date": "28 Jan 2026", "time": "15:19",
                    "upi_id": "test@okbank"}

    def test_few_fields_names_unknown_not_recompressed(self):
        name, method = name_tamper_v3(
            self.CLEAN_FIELDS, [], None, 0.1, None, fused_score=0.9,
            n_fields_found=1)
        self.assertEqual(name, "unknown")
        self.assertEqual(method, "insufficient-evidence")

    def test_many_fields_keeps_recompressed_fallback(self):
        name, method = name_tamper_v3(
            self.CLEAN_FIELDS, [], None, 0.1, None, fused_score=0.9,
            n_fields_found=5)
        self.assertEqual(name, "recompressed")
        self.assertEqual(method, "global:no-field")


class TestWordBoxMerge(unittest.TestCase):
    def test_non_overlapping_words_are_not_duplicates(self):
        # Regression test (Dec 2026): the overlap was computed as
        # (min-max) * (min-max) without clamping, so two boxes that
        # miss in BOTH dimensions gave a negative x negative =
        # positive "overlap" and every word falsely matched an
        # unrelated one, scrambling the word list.
        base = [{"text": "To", "x": 202, "y": 280, "w": 29, "h": 20,
                 "conf": 96.0},
                {"text": "Kartik", "x": 240, "y": 279, "w": 75, "h": 21,
                 "conf": 90.0}]
        extra = [{"text": "Completed", "x": 262, "y": 617, "w": 124,
                  "h": 23, "conf": 95.0}]
        merged, added = _merge_word_boxes(base, extra)
        self.assertEqual(added, 1)
        self.assertEqual([w["text"] for w in merged],
                         ["To", "Kartik", "Completed"])

    def test_identical_word_is_not_added_twice(self):
        base = [{"text": "To", "x": 202, "y": 280, "w": 29, "h": 20,
                 "conf": 90.0}]
        extra = [{"text": "To", "x": 202, "y": 280, "w": 29, "h": 20,
                 "conf": 96.0}]
        merged, added = _merge_word_boxes(base, extra)
        self.assertEqual(added, 0)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["conf"], 96.0)


if __name__ == "__main__":
    unittest.main()
