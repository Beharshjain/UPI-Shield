"""Rule checks on the *text* visible in a receipt.

These checks do not look at pixels at all — they look at what the
receipt *says* — so they catch things a CNN cannot:
  * an amount whose digits were changed but whose amount-in-words
    line still says the old amount (the classic UPI forgery),
  * a UTR that is not 12 digits,
  * a date that cannot exist (32 Nov) or a time like 25:71,
  * an amount whose formatting is wrong (missing paise, bad commas).

Input is a dict of field strings, which can come from OCR
(src/ocr.py) or from values the user types in the app. Each check
returns (name, passed, detail). A failed check is evidence of
tampering, never proof on its own — the fusion model weighs it
together with the CNN and ELA scores.
"""
import re
from datetime import datetime

from src.generate_data import num_to_words


def check_utr(utr):
    if utr is None:
        return ("UTR present", False, "no UTR found on the receipt")
    utr = str(utr).strip()
    if re.fullmatch(r"\d{12}", utr):
        return ("UTR format (12 digits)", True, f"{utr[:4]}…{utr[-4:]}")
    return ("UTR format (12 digits)", False,
            f"'{utr}' is not 12 digits")


def check_amount(amount_str):
    if amount_str is None:
        return ("Amount format", False, "no amount found")
    s = str(amount_str).strip().replace("\u20b9", "").replace("Rs", "").strip()
    if re.fullmatch(r"\d{1,3}(,\d{2,3})*\.\d{2}|\d+\.\d{2}", s):
        return ("Amount format", True, f"\u20b9{s}")
    return ("Amount format", False, f"'{amount_str}' is not a valid amount")


def check_amount_words(amount_str, words_line):
    """The amount in figures must match the amount in words."""
    if amount_str is None or words_line is None:
        return ("Amount vs words", None, "need both amount and words line")
    s = str(amount_str).replace("\u20b9", "").replace(",", "").strip()
    try:
        rupees = int(float(s))
    except ValueError:
        return ("Amount vs words", False, f"amount '{amount_str}' unreadable")
    expected = num_to_words(rupees).lower()
    got = re.sub(r"[^a-z ]", " ", str(words_line).lower())
    got = re.sub(r"\s+", " ", got).strip()
    got = got.replace("rupees", "").replace("only", "").strip()
    if expected == got:
        return ("Amount vs words", True, f"figures and words agree (\u20b9{rupees:,})")
    return ("Amount vs words", False,
            f"figures say {num_to_words(rupees)} but words say '{words_line.strip()}'")


def check_date(date_str, time_str=None):
    if date_str is None:
        return ("Date valid", False, "no date found")
    m = re.search(r"(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})", str(date_str))
    if not m:
        return ("Date valid", False, f"'{date_str}' not a readable date")
    try:
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)[:3]} {m.group(3)}",
                               "%d %b %Y")
    except ValueError:
        return ("Date valid", False, f"'{date_str}' is not a real calendar date")
    if dt.year < 2020 or dt.year > datetime.now().year + 1:
        return ("Date valid", False, f"date {dt.date()} looks implausible")
    # v2 fix: a receipt date in the future cannot be genuine — the
    # generator used to sample dates up to Dec 2026 regardless of the
    # generation date, so genuine receipts could carry future dates
    # and a tampered date could too. A future date is now a violation.
    if dt.date() > datetime.now().date():
        return ("Date valid", False,
                f"date {dt.date()} is in the future")
    if time_str:
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(time_str).strip()):
            return ("Time valid", False, f"'{time_str}' is not a real time")
        return ("Date + time valid", True, f"{dt.date()} {time_str}")
    return ("Date valid", True, str(dt.date()))


def check_upi_id(upi_id):
    if upi_id is None:
        return ("UPI ID format", None, "no UPI ID found")
    if re.fullmatch(r"[a-z0-9._\-]+@[a-z]+", str(upi_id).strip().lower()):
        return ("UPI ID format", True, str(upi_id))
    return ("UPI ID format", False, f"'{upi_id}' is not a UPI ID")


def run_rule_checks(fields):
    """fields: dict with optional keys utr, amount, words, date, time, upi_id.

    Returns (checks, n_violations) where checks is a list of
    (name, passed, detail); passed is True/False/None (not checkable).
    """
    checks = [
        check_utr(fields.get("utr")),
        check_amount(fields.get("amount")),
        check_amount_words(fields.get("amount"), fields.get("words")),
        check_date(fields.get("date"), fields.get("time")),
        check_upi_id(fields.get("upi_id")),
    ]
    violations = sum(1 for _, ok, _ in checks if ok is False)
    return checks, violations
