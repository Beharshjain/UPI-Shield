"""Unit tests for the v2 generalisation fix (src/generate_data.py
layout D / date fix / subtle oversampling, src/rules.py future-date
check, src/naming.py evidence-based naming).

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import random
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DIFFICULTY_MIX, GEN_TEMPLATE, TRAIN_TEMPLATES  # noqa: E402
from src.generate_data import (  # noqa: E402
    _parse_date, apply_tamper, random_payment, render_base)
from src.naming import name_tamper  # noqa: E402
from src.rules import check_date  # noqa: E402


class TestDateFix(unittest.TestCase):
    def test_future_date_fails(self):
        future = (date.today() + timedelta(days=5)).strftime("%d %b %Y")
        _, ok, detail = check_date(future)
        self.assertFalse(ok)
        self.assertIn("future", detail)

    def test_today_ok(self):
        _, ok, _ = check_date(date.today().strftime("%d %b %Y"), "12:00")
        self.assertTrue(ok)

    def test_random_payments_never_future(self):
        rng = random.Random(0)
        for _ in range(100):
            pay = random_payment(rng)
            self.assertLessEqual(_parse_date(pay["date"]), date.today())

    def test_date_tamper_never_future(self):
        rng = random.Random(1)
        for _ in range(50):
            pay = random_payment(rng)
            img, boxes = render_base(pay, rng, "A")
            _, _, shown = apply_tamper(img, pay, boxes, "date_changed",
                                       "subtle", rng)
            self.assertLessEqual(_parse_date(shown["date"]), date.today())


class TestLayoutD(unittest.TestCase):
    def test_gen_template_is_D(self):
        self.assertEqual(GEN_TEMPLATE, "D")
        self.assertNotIn("D", TRAIN_TEMPLATES)
        # Round 3 tried E/F in training; they did not help and were
        # set aside, so the shipped recipe trains on A/B/C only.
        self.assertNotIn("E", TRAIN_TEMPLATES)
        self.assertNotIn("F", TRAIN_TEMPLATES)

    def test_layouts_EF_render(self):
        # E/F rendering code was removed with the round-3 revert;
        # this now checks the four shipped layouts render.
        rng = random.Random(6)
        pay = random_payment(rng)
        for t in ["A", "B", "C", "D"]:
            img, boxes = render_base(pay, rng, t)
            self.assertEqual(img.size, (360, 640))
            self.assertIn("amount", boxes)
            self.assertIn("utr", boxes)

    def test_layout_D_renders(self):
        rng = random.Random(2)
        pay = random_payment(rng)
        img, boxes = render_base(pay, rng, "D")
        self.assertEqual(img.size, (360, 640))
        self.assertIn("amount", boxes)
        self.assertIn("utr", boxes)

    def test_layout_D_differs_from_AB(self):
        rng = random.Random(3)
        pay = random_payment(rng)
        img_d, _ = render_base(pay, rng, "D")
        img_a, _ = render_base(pay, rng, "A")
        diff = np.abs(np.asarray(img_d, dtype=float)
                      - np.asarray(img_a, dtype=float)).mean()
        self.assertGreater(diff, 5.0)

    def test_render_jitter_moves_fields(self):
        rng1, rng2 = random.Random(4), random.Random(5)
        pay = random_payment(rng1)
        img1, _ = render_base(pay, rng1, "A")
        img2, _ = render_base(pay, rng2, "A")
        self.assertFalse(np.array_equal(np.asarray(img1), np.asarray(img2)))

    def test_subtle_oversampled(self):
        self.assertGreaterEqual(DIFFICULTY_MIX["subtle"], 0.70)


class TestNaming(unittest.TestCase):
    def test_amount_words_mismatch_names_amount(self):
        from src.model import load_image  # noqa: F401 - unused, keep import light
        from PIL import Image
        img = Image.new("RGB", (360, 640), (255, 255, 255))
        fields = {"utr": "123456789012", "amount": "₹721.00",
                  "words": "Rupees Seven Hundred Twenty Only",
                  "date": "07 Feb 2025", "time": "04:39",
                  "upi_id": "test@okbank"}
        from src.rules import run_rule_checks
        checks, _ = run_rule_checks(fields)
        probs = np.ones(7) / 7
        name, method, _ = name_tamper(
            img, fields, checks, probs,
            ["genuine", "amount_changed", "utr_changed", "name_changed",
             "date_changed", "pasted_block", "recompressed"],
            word_boxes=[], heatmap=None)
        self.assertEqual(name, "amount_changed")
        self.assertEqual(method, "rule:amount-words")


if __name__ == "__main__":
    unittest.main()
