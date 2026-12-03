"""Unit tests for the rule checks (src/rules.py).

Run from the repo root:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rules import (check_amount, check_amount_words, check_date,  # noqa: E402
                       check_utr, run_rule_checks)


class TestRules(unittest.TestCase):
    def test_utr_ok(self):
        name, ok, _ = check_utr("123456789012")
        self.assertTrue(ok)

    def test_utr_short_fails(self):
        _, ok, _ = check_utr("12345")
        self.assertFalse(ok)

    def test_utr_leading_zero_ok(self):
        _, ok, _ = check_utr("011308523156")
        self.assertTrue(ok)

    def test_amount_format_ok(self):
        _, ok, _ = check_amount("₹1,234.00")
        self.assertTrue(ok)

    def test_amount_format_bad(self):
        _, ok, _ = check_amount("1234")
        self.assertFalse(ok)

    def test_amount_words_agree(self):
        _, ok, _ = check_amount_words("₹1,234.00",
                                      "Rupees One Thousand Two Hundred Thirty Four Only")
        self.assertTrue(ok)

    def test_amount_words_mismatch_caught(self):
        # The classic forgery: digits changed, words line forgotten.
        _, ok, detail = check_amount_words(
            "₹721.00", "Rupees Seven Hundred Twenty Only")
        self.assertFalse(ok)
        self.assertIn("Seven Hundred Twenty One", detail)

    def test_date_ok(self):
        _, ok, _ = check_date("12 Nov 2025", "14:32")
        self.assertTrue(ok)

    def test_impossible_date_fails(self):
        _, ok, _ = check_date("32 Nov 2025")
        self.assertFalse(ok)

    def test_impossible_time_fails(self):
        name, ok, _ = check_date("12 Nov 2025", "25:71")
        self.assertFalse(ok)

    def test_genuine_fields_zero_violations(self):
        fields = {"utr": "123456789012", "amount": "₹5,227.00",
                  "words": "Rupees Five Thousand Two Hundred Twenty Seven Only",
                  "date": "07 Feb 2025", "time": "04:39",
                  "upi_id": "nikhildas@okbank"}
        _, violations = run_rule_checks(fields)
        self.assertEqual(violations, 0)


if __name__ == "__main__":
    unittest.main()
