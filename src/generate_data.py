"""Synthetic UPI success-screenshot generator.

Why synthetic: a real UPI screenshot contains a real person's name,
bank account, phone number and UTR. Publishing or training on those
would leak personal financial data, so no real screenshot is used
anywhere in this project. Instead every image is drawn from scratch
with PIL in *generic* layouts — deliberately NOT a copy of Google Pay,
PhonePe, Paytm or any other app's screen, logo or branding.

Four layout templates:
  * A — centred layout, green accent (trained on)
  * B — left-aligned layout, teal accent, dark header (trained on)
  * C — payee-first layout, blue accent, bordered card (trained on
    since v2; was the v1 unseen-layout test)
  * D — amount-first layout, purple accent, cream background, amber
    rule, UTR last (NEVER trained on: the v2 unseen-layout test)
  * E — amount-LAST layout, orange accent, blue-grey background,
    card before amount (NEVER trained on: the v3 unseen-layout test,
    a clean held-out set — D was used to tune v2, so E is the
    uncontaminated generalisation test for v3)
  (Round 3 of the v2 fix also tried training layouts E and F with
  tinted backgrounds; they did not help and were set aside — see
  src/config.py. The v3 layout E is a NEW, different layout that
  reuses the letter E only because the old E/F code was removed;
  it is not the round-3 layout E.)

Two classes:
  * genuine   — one clean render, consistent font / size / colour.
  * tampered  — the same render with one realistic edit applied:
      amount_changed  the amount is re-typed (words line NOT updated,
                      so amount-vs-words disagree — the OCR check
                      catches this even when the CNN does not)
      utr_changed     one or more UTR digits re-typed
      name_changed    the payee name re-typed
      date_changed    the date re-typed
      pasted_block    a text block pasted in with a mismatched
                      background / font (a copy-paste forgery)
      recompressed    the whole image re-saved at low JPEG quality
                      (double-compression artefacts)

Hard negatives: 200 genuine images are JPEG re-compressed (q50-70)
but keep the genuine label, so the model cannot learn the shortcut
"compressed = fake".

Difficulty (how visible the edit is):
  * easy    different font family, bigger size, shifted colour
  * subtle  exactly one character/digit changed, same font and size
            (v2 adds a second subtle variant: same font, 1 px shift
            and a near-identical colour, so "subtle" is not one
            single rendering the model can memorise)
  * hard    whole value changed in the same font, size off by 1 px,
            then the whole image is JPEG re-compressed to blend seams

v2 changes (Dec 2026 — the generalisation fix):
  * Layout D added as the new held-out layout; C joins training.
  * Per-image randomisation: element y-positions (+/-5 px), amount
    and title font sizes (+/-2 px), row spacing (30-33 px), card
    position (+/-6 px), background shade, card-fill shade, accent
    shade, and one adjacent row-order swap with p=0.5 — so the model
    cannot memorise fixed pixel positions for any field.
  * Train-split augmentation baked in at generation time
    (TRAIN_AUG_PROB of train images get one of: JPEG q50-95,
    95-100% centre-crop resized back, brightness/contrast jitter).
    Val / test / gen_test images are never augmented. Round 3
    gentled this (was 0.60 / q30-95): heavy JPEG augmentation made
    genuine train images look recompressed, blurring the "hard"
    tamper signal.
  * Round 3 of the fix tried fixing font sizes / accent colours
    per template and adding training layouts E and F; neither
    improved the unseen-layout score, so the round-2 recipe above
    is the shipped one. Both rounds are reported in the README.
  * Subtle tampers oversampled (DIFFICULTY_MIX subtle 0.35 -> 0.70).
  * DATE BUG FIXED (v1): dates are now sampled in the past 365 days
    from the generation day, never in the future; the date tamper
    also never produces a future date. src/rules.py now flags a
    future receipt date as a violation too.

Every image gets one row in data/manifest.csv with its label,
tamper type, difficulty, template, the true field values AND the
values actually shown in the image (shown_* — these are what OCR
would read; for a tampered amount, shown_amount differs from amount
while the words line still says the old amount). Splits are
stratified per (label, tamper_type, difficulty, template).
All randomness is seeded (seed 42); dates are sampled relative to
the generation day, so re-running on a later day shifts the date
range forward (never into the future).

Run from the repo root:
    python -m src.generate_data
"""
import csv
import io
import random
import textwrap
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from src.config import (
    CANVAS_H,
    CANVAS_W,
    DATA_DIR,
    DIFFICULTY_MIX,
    GEN_TEMPLATE,
    MANIFEST,
    N_GEN_GENUINE,
    N_GEN_TAMPERED,
    N_GENUINE,
    N_RECOMPRESSED_GENUINE,
    N_TAMPERED_PER_TYPE,
    RAW_DIR,
    SEED,
    SPLIT,
    TRAIN_AUG_BRIGHTNESS,
    TRAIN_AUG_CONTRAST,
    TRAIN_AUG_CROP,
    TRAIN_AUG_JPEG_Q,
    TRAIN_AUG_PROB,
    TRAIN_TEMPLATES,
)

FONT_DIR = Path("/usr/share/fonts/truetype")
FONTS = {
    "sans": FONT_DIR / "dejavu/DejaVuSans.ttf",
    "sans_b": FONT_DIR / "dejavu/DejaVuSans-Bold.ttf",
    "serif": FONT_DIR / "dejavu/DejaVuSerif.ttf",
    "serif_b": FONT_DIR / "dejavu/DejaVuSerif-Bold.ttf",
    "mono": FONT_DIR / "dejavu/DejaVuSansMono.ttf",
    "mono_b": FONT_DIR / "dejavu/DejaVuSansMono-Bold.ttf",
    "lib_sans": FONT_DIR / "liberation/LiberationSans-Regular.ttf",
    "lib_serif": FONT_DIR / "liberation/LiberationSerif-Regular.ttf",
}

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun", "Sai", "Reyansh", "Krishna",
    "Ishaan", "Rohan", "Kabir", "Ananya", "Diya", "Aadhya", "Myra",
    "Sara", "Ira", "Priya", "Anika", "Navya", "Riya", "Aryan", "Vihaan",
    "Rahul", "Neha", "Pooja", "Amit", "Sneha", "Karan", "Meera",
    "Vikram", "Nisha", "Ravi", "Kavya", "Manish", "Divya", "Suresh",
    "Anjali", "Deepak", "Shreya", "Nikhil",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Mehta", "Iyer", "Reddy",
    "Khan", "Singh", "Joshi", "Nair", "Das", "Mishra", "Agarwal",
    "Chopra", "Bhatt", "Rao", "Menon", "Kulkarni", "Trivedi",
]

GREEN = (16, 140, 70)
TEAL = (13, 92, 110)
BLUE = (26, 90, 180)
PURPLE = (94, 46, 164)
ORANGE = (200, 110, 20)
BURGUNDY = (140, 30, 50)
AMBER = (200, 150, 40)
DARK = (20, 20, 20)
GREY = (110, 110, 110)
CARD = (245, 245, 245)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SLATE = (23, 58, 74)
CREAM = (250, 247, 240)


def font(name, size):
    return ImageFont.truetype(str(FONTS[name]), size)


def _jitter_colour(base, rng, amt=8):
    """Same hue, slightly different shade — per-image colour jitter."""
    return tuple(max(0, min(255, c + rng.randint(-amt, amt))) for c in base)


def _ones(n):
    return ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven",
            "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen",
            "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen",
            "Nineteen"][n]


def _tens(n):
    return ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty",
            "Seventy", "Eighty", "Ninety"][n]


def num_to_words(n):
    """Indian-English words for 1..99,999 (no 'lakh' — plain thousand)."""
    if n == 0:
        return "Zero"
    parts = []
    if n >= 1000:
        parts.append(num_to_words(n // 1000) + " Thousand")
        n %= 1000
    if n >= 100:
        parts.append(_ones(n // 100) + " Hundred")
        n %= 100
    if n >= 20:
        parts.append(_tens(n // 10))
        n %= 10
    if n > 0:
        parts.append(_ones(n))
    return " ".join(parts)


def fmt_amount(paise_amount):
    return f"\u20b9{paise_amount:,.2f}"


def random_payment(rng):
    """One random (fake) payment's field values. Nothing here is real.

    v2: the date is sampled in the past 365 days from today, so a
    genuine receipt can never carry a future date.
    """
    amount = rng.choice([rng.randint(10, 999), rng.randint(1000, 9999),
                         rng.randint(100, 999)])
    paise = amount * 100 + rng.choice([0, 0, 50, 25])
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    utr = "".join(rng.choice("0123456789") for _ in range(12))
    today = date.today()
    dt = today - timedelta(days=rng.randint(0, 364))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    date_str = f"{dt.day:02d} {months[dt.month - 1]} {dt.year}"
    hour = rng.randint(0, 23)
    minute = rng.randint(0, 59)
    time = f"{hour:02d}:{minute:02d}"
    return {
        "amount_paise": paise,
        "amount_str": fmt_amount(paise / 100),
        "amount_words": f"Rupees {num_to_words(int(paise // 100))} Only",
        "payee": name,
        "utr": utr,
        "date": date_str,
        "time": time,
        "upi_id": f"{first.lower()}{last.lower()}@okbank",
        "from_acct": f"\u2022\u2022 {rng.randint(1000, 9999)}",
    }


def draw_check(draw, cx, cy, r, colour):
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    draw.line([(cx - r * 0.45, cy), (cx - r * 0.1, cy + r * 0.35),
               (cx + r * 0.5, cy - r * 0.35)], fill=WHITE, width=5)


def _draw_rows(d, boxes, rows, card_top, card_fill, border=None,
               row_h=32, margin=20):
    """Draw the details card rows; returns card bottom y."""
    card_bottom = card_top + 16 + row_h * len(rows) + 12
    if border:
        d.rounded_rectangle([margin, card_top, CANVAS_W - margin, card_bottom],
                            radius=14, fill=card_fill, outline=border, width=2)
    else:
        d.rounded_rectangle([margin, card_top, CANVAS_W - margin, card_bottom],
                            radius=14, fill=card_fill)
    y = card_top + 16
    for label, value, fam, key in rows:
        d.text((margin + 16, y), label, font=font("sans", 14), fill=GREY)
        vw = d.textlength(value, font=font(fam, 14))
        vx = CANVAS_W - margin - 16 - vw
        d.text((vx, y), value, font=font(fam, 14), fill=DARK)
        boxes[key] = (vx - 4, y - 2, vx + vw + 4, y + 20)
        y += row_h
    return card_bottom


def _maybe_swap_order(order, rng):
    """One adjacent row-order swap with p=0.5 (v2 layout jitter)."""
    order = list(order)
    if len(order) > 2 and rng.random() < 0.5:
        i = rng.randrange(len(order) - 1)
        order[i], order[i + 1] = order[i + 1], order[i]
    return order


def render_base(pay, rng, template="A"):
    """Draw one clean (genuine) receipt. Returns (image, field_boxes).

    v2: positions, font sizes, spacing, background/card shades and
    (sometimes) row order are jittered per image, so no field sits
    at a fixed pixel position the model could memorise.
    """
    if template not in ("A", "B", "C", "D", "E"):
        raise ValueError(f"unknown template {template!r}")
    bg = _jitter_colour(WHITE, rng, 4) if template in ("A", "B", "C") else \
        _jitter_colour({"D": CREAM, "E": (235, 240, 245),
                        "F": (240, 248, 240)}[template], rng, 4)
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), bg)
    d = ImageDraw.Draw(img)
    boxes = {"bg": bg}
    # Per-image jitter, all small enough that sections never overlap.
    # Font sizes are jittered per image (round-2 recipe). Round 3
    # tried fixing them per template to protect the "easy" tamper
    # signal; it did not improve the unseen-layout score, so the
    # jittered recipe is kept. Positions, row spacing and
    # background/card shades are also jittered.
    jy = lambda: rng.randint(-5, 5)  # noqa: E731
    amt_size = 34 + rng.choice([-2, -1, 0, 0, 1, 2])
    title_size = rng.choice([17, 18, 18, 19])
    row_h = rng.choice([30, 31, 32, 32, 33])
    card_dy = rng.randint(-6, 6)
    boxes["amount_size"] = amt_size

    # Status bar (generic, no brand).
    d.rectangle([0, 0, CANVAS_W, 28], fill=(238, 238, 238))
    d.text((14, 6), pay["time"], font=font("sans_b", 13), fill=DARK)
    d.text((CANVAS_W - 52, 6), "5G  92%", font=font("sans", 13), fill=DARK)

    rows_all = {
        "utr": ("UTR / Transaction ID", pay["utr"], "mono", "utr"),
        "date": ("Date", pay["date"], "sans", "date"),
        "time": ("Time", pay["time"], "sans", "time"),
        "name": ("Paid to", pay["payee"], "sans", "name_row"),
        "upi": ("UPI ID", pay["upi_id"], "sans", "upi_row"),
        "from": ("From account", pay["from_acct"], "sans", "from_row"),
        "method": ("Payment method", "UPI", "sans", "method_row"),
    }

    if template == "A":
        accent = _jitter_colour(GREEN, rng)
        d.text((16, 42), "\u2039", font=font("sans_b", 22), fill=DARK)
        d.text((150, 46 + jy()), "Payment", font=font("sans_b", title_size), fill=DARK)
        draw_check(d, CANVAS_W // 2, 118 + jy(), 34, accent)
        d.text((108, 162 + jy()), "Payment Successful", font=font("sans_b", 20), fill=accent)
        amt_f = font("sans_b", amt_size)
        w = d.textlength(pay["amount_str"], font=amt_f)
        x0 = (CANVAS_W - w) / 2 + rng.randint(-5, 5)
        ay = 196 + jy()
        d.text((x0, ay), pay["amount_str"], font=amt_f, fill=DARK)
        boxes["amount"] = (x0 - 4, ay, x0 + w + 4, ay + amt_size + 6)
        txt = f"Paid to {pay['payee']}"
        w = d.textlength(txt, font=font("sans", 16))
        py = 240 + jy()
        d.text(((CANVAS_W - w) / 2, py), txt, font=font("sans", 16), fill=GREY)
        boxes["payee"] = ((CANVAS_W - w) / 2 - 4, py, (CANVAS_W + w) / 2 + 4, py + 22)
        boxes["payee_align"] = "center"
        boxes["payee_draw_x"] = None
        words = textwrap.wrap(pay["amount_words"], width=38)
        y = 268 + jy()
        for line in words:
            w = d.textlength(line, font=font("sans", 13))
            d.text(((CANVAS_W - w) / 2, y), line, font=font("sans", 13), fill=GREY)
            y += 18
        boxes["words"] = (20, 268, CANVAS_W - 20, y)
        order = _maybe_swap_order(
            ["utr", "date", "time", "name", "upi", "from", "method"], rng)
        card_fill = _jitter_colour(CARD, rng, 5)
        _draw_rows(d, boxes, [rows_all[k] for k in order], 312 + card_dy,
                   card_fill, row_h=row_h)
        boxes["card_fill"] = card_fill
        boxes["card_is_white"] = False
    elif template == "B":
        accent = _jitter_colour(TEAL, rng)
        d.rectangle([0, 28, CANVAS_W, 76], fill=SLATE)
        d.text((16, 42), "Payment", font=font("sans_b", title_size), fill=WHITE)
        d.text((CANVAS_W - 52, 44), "UPI", font=font("sans", 14), fill=(180, 210, 220))
        dx = rng.randint(-4, 4)
        draw_check(d, 46 + dx, 120 + jy(), 24, accent)
        d.text((82 + dx, 110 + jy()), "Payment Successful", font=font("sans_b", 18), fill=accent)
        amt_f = font("sans_b", amt_size - 2)
        ay = 158 + jy()
        d.text((24 + dx, ay), pay["amount_str"], font=amt_f, fill=DARK)
        w = d.textlength(pay["amount_str"], font=amt_f)
        boxes["amount"] = (24 + dx - 4, ay, 24 + dx + w + 4, ay + amt_size + 4)
        boxes["amount_size"] = amt_size - 2
        txt = f"Paid to {pay['payee']}"
        py = 204 + jy()
        d.text((24 + dx, py), txt, font=font("sans", 16), fill=GREY)
        w = d.textlength(txt, font=font("sans", 16))
        boxes["payee"] = (24 + dx - 4, py, 24 + dx + w + 4, py + 22)
        boxes["payee_align"] = "left"
        boxes["payee_draw_x"] = 24
        words = textwrap.wrap(pay["amount_words"], width=44)
        y = 232 + jy()
        for line in words:
            d.text((24 + dx, y), line, font=font("sans", 13), fill=GREY)
            y += 18
        boxes["words"] = (20, 232, CANVAS_W - 20, y)
        order = _maybe_swap_order(
            ["utr", "name", "date", "time", "upi", "from", "method"], rng)
        card_fill = _jitter_colour(CARD, rng, 5)
        _draw_rows(d, boxes, [rows_all[k] for k in order], 292 + card_dy,
                   card_fill, row_h=row_h)
        boxes["card_fill"] = card_fill
        boxes["card_is_white"] = False
    elif template == "C":
        accent = _jitter_colour(BLUE, rng)
        d.text((150, 44 + jy()), "Receipt", font=font("sans_b", title_size), fill=accent)
        draw_check(d, CANVAS_W // 2, 108 + jy(), 30, accent)
        txt = f"Paid to {pay['payee']}"
        w = d.textlength(txt, font=font("sans", 16))
        py = 152 + jy()
        d.text(((CANVAS_W - w) / 2, py), txt, font=font("sans", 16), fill=GREY)
        boxes["payee"] = ((CANVAS_W - w) / 2 - 4, py, (CANVAS_W + w) / 2 + 4, py + 22)
        boxes["payee_align"] = "center"
        boxes["payee_draw_x"] = None
        amt_f = font("sans_b", amt_size)
        w = d.textlength(pay["amount_str"], font=amt_f)
        x0 = (CANVAS_W - w) / 2 + rng.randint(-5, 5)
        ay = 182 + jy()
        d.text((x0, ay), pay["amount_str"], font=amt_f, fill=DARK)
        boxes["amount"] = (x0 - 4, ay, x0 + w + 4, ay + amt_size + 6)
        d.text((118, 226 + jy()), "Payment Successful", font=font("sans_b", 16), fill=accent)
        words = textwrap.wrap(pay["amount_words"], width=38)
        y = 254 + jy()
        for line in words:
            w = d.textlength(line, font=font("sans", 13))
            d.text(((CANVAS_W - w) / 2, y), line, font=font("sans", 13), fill=GREY)
            y += 18
        boxes["words"] = (20, 254, CANVAS_W - 20, y)
        order = _maybe_swap_order(
            ["date", "time", "utr", "name", "upi", "method", "from"], rng)
        card_fill = _jitter_colour(WHITE, rng, 3)
        _draw_rows(d, boxes, [rows_all[k] for k in order], 292 + card_dy,
                   card_fill, border=(205, 205, 205), row_h=row_h)
        boxes["card_fill"] = card_fill
        boxes["card_is_white"] = True
    elif template == "D":  # template D — unseen layout (v2): amount-first, purple
        # accent, cream background, amber rule, UTR row last.
        accent = _jitter_colour(PURPLE, rng)
        d.text((16, 44 + jy()), "PAYMENT RECEIPT",
               font=font("sans_b", 15), fill=SLATE)
        ry = 66 + jy()
        d.rectangle([16, ry, CANVAS_W - 16, ry + 3],
                    fill=_jitter_colour(AMBER, rng))
        amt_f = font("sans_b", amt_size + 2)
        ax = 16 + rng.randint(-3, 3)
        ay = 84 + jy()
        d.text((ax, ay), pay["amount_str"], font=amt_f, fill=DARK)
        w = d.textlength(pay["amount_str"], font=amt_f)
        boxes["amount"] = (ax - 4, ay, ax + w + 4, ay + amt_size + 8)
        boxes["amount_size"] = amt_size + 2
        draw_check(d, 30, 152 + jy(), 16, accent)
        d.text((56, 142 + jy()), "Payment Successful",
               font=font("sans_b", 17), fill=accent)
        txt = f"Paid to {pay['payee']}"
        py = 182 + jy()
        d.text((16, py), txt, font=font("sans", 16), fill=GREY)
        w = d.textlength(txt, font=font("sans", 16))
        boxes["payee"] = (16 - 4, py, 16 + w + 4, py + 22)
        words = textwrap.wrap(pay["amount_words"], width=44)
        y = 210 + jy()
        for line in words:
            d.text((16, y), line, font=font("sans", 13), fill=GREY)
            y += 18
        boxes["words"] = (16, 210, CANVAS_W - 16, y)
        order = _maybe_swap_order(
            ["method", "from", "upi", "name", "date", "time", "utr"], rng)
        card_fill = _jitter_colour(WHITE, rng, 3)
        _draw_rows(d, boxes, [rows_all[k] for k in order], 296 + card_dy,
                   card_fill, border=(210, 180, 120), row_h=row_h, margin=16)
        boxes["card_fill"] = card_fill
        boxes["card_is_white"] = True
        boxes["payee_align"] = "left"
        boxes["payee_draw_x"] = 16
    elif template == "E":  # template E — unseen layout (v3): amount LAST.
        # Structurally different from A-D: success + payee + words,
        # then the details card, then the amount large at the bottom
        # (in A-D the amount is at the top/middle). Orange accent,
        # blue-grey background, slate title. NEVER trained on.
        accent = _jitter_colour(ORANGE, rng)
        d.text((16, 44 + jy()), "UPI RECEIPT",
               font=font("sans_b", 15), fill=SLATE)
        draw_check(d, CANVAS_W // 2, 108 + jy(), 30, accent)
        d.text((118, 152 + jy()), "Payment Successful",
               font=font("sans_b", 16), fill=accent)
        txt = f"Paid to {pay['payee']}"
        w = d.textlength(txt, font=font("sans", 16))
        py = 182 + jy()
        d.text(((CANVAS_W - w) / 2, py), txt, font=font("sans", 16), fill=GREY)
        boxes["payee"] = ((CANVAS_W - w) / 2 - 4, py, (CANVAS_W + w) / 2 + 4, py + 22)
        boxes["payee_align"] = "center"
        boxes["payee_draw_x"] = None
        words = textwrap.wrap(pay["amount_words"], width=38)
        y = 210 + jy()
        for line in words:
            w = d.textlength(line, font=font("sans", 13))
            d.text(((CANVAS_W - w) / 2, y), line, font=font("sans", 13), fill=GREY)
            y += 18
        boxes["words"] = (20, 210, CANVAS_W - 20, y)
        order = _maybe_swap_order(
            ["name", "upi", "utr", "method", "from", "date", "time"], rng)
        card_fill = _jitter_colour(WHITE, rng, 3)
        _draw_rows(d, boxes, [rows_all[k] for k in order], 252 + card_dy,
                   card_fill, border=(180, 190, 200), row_h=row_h, margin=24)
        boxes["card_fill"] = card_fill
        boxes["card_is_white"] = True
        # Amount last, large, centred at the bottom of the receipt.
        lab = "AMOUNT PAID"
        w = d.textlength(lab, font=font("sans", 12))
        ly = 506 + jy()
        d.text(((CANVAS_W - w) / 2, ly), lab, font=font("sans", 12), fill=GREY)
        amt_f = font("sans_b", amt_size + 2)
        w = d.textlength(pay["amount_str"], font=amt_f)
        x0 = (CANVAS_W - w) / 2 + rng.randint(-5, 5)
        ay = 526 + jy()
        d.text((x0, ay), pay["amount_str"], font=amt_f, fill=DARK)
        boxes["amount"] = (x0 - 4, ay, x0 + w + 4, ay + amt_size + 8)
        boxes["amount_size"] = amt_size + 2
    else:
        raise ValueError(f"unknown template {template!r}")
    foot = "UPI  •  Secured Payment"
    w = d.textlength(foot, font=font("sans", 12))
    d.text(((CANVAS_W - w) / 2, 592), foot, font=font("sans", 12), fill=GREY)
    return img, boxes


def _erase(d, box, fill):
    d.rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], fill=fill)


def _change_one_char(s, rng, digits_only=False):
    i = rng.randrange(len(s))
    chars = "0123456789" if digits_only else "abcdefghijklmnopqrstuvwxyz"
    old = s[i]
    pool = [c for c in chars if c != old.lower()]
    new = rng.choice(pool)
    if old.isupper():
        new = new.upper()
    return s[:i] + new + s[i + 1:]


def _subtle_style(rng):
    """v2: two subtle renderings — exact same font/colour, or same
    font with a 1 px shift and a near-identical colour. Both are
    "one character changed, same font" to a reader."""
    if rng.random() < 0.5:
        return rng.choice([0, 1]), 0, DARK
    return rng.choice([-1, 0, 1]), rng.choice([-1, 0, 1]), (18, 18, 18)


def _new_amount(pay, rng, subtle=False):
    if subtle:
        rupees = str(int(pay["amount_paise"] // 100))
        new_rupees = _change_one_char(rupees, rng, digits_only=True)
        if new_rupees == rupees or new_rupees.startswith("0"):
            new_rupees = str(int(rupees) + 1)
        new_paise = int(new_rupees) * 100 + pay["amount_paise"] % 100
    else:
        new_paise = pay["amount_paise"]
        while new_paise == pay["amount_paise"]:
            new_paise = rng.randint(1000, 999900)
    return new_paise, fmt_amount(new_paise / 100)


def _recompress(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _parse_date(date_str):
    months = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
              "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
    day, mon, year = date_str.split()
    return date(int(year), months[mon], int(day))


def _fmt_date(dt):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return f"{dt.day:02d} {months[dt.month - 1]} {dt.year}"


def apply_tamper(img, pay, boxes, tamper, difficulty, rng):
    """Apply one tamper. Returns (image, note, shown_changes).

    shown_changes maps manifest field names to the value actually
    visible in the image after tampering (what OCR would read).
    The words line is never updated on an amount tamper.
    v2: a tampered date is never in the future (same rule as genuine
    dates — see random_payment).
    """
    d = ImageDraw.Draw(img)
    card_fill = boxes["card_fill"]
    shown = {}
    if tamper == "amount_changed":
        new_paise, new_str = _new_amount(pay, rng, subtle=(difficulty == "subtle"))
        _erase(d, boxes["amount"], boxes["bg"])
        if difficulty == "easy":
            f, col, dx, dy = font("serif_b", 38), (26, 58, 138), 3, 0
        elif difficulty == "subtle":
            dx, dy, col = _subtle_style(rng)
            f = font("sans_b", boxes.get("amount_size", 34))
        else:
            f, col, dx, dy = font("sans_b", boxes.get("amount_size", 34) + 1), (17, 17, 17), 0, 0
        d.text((boxes["amount"][0] + 4 + dx, boxes["amount"][1] + dy), new_str,
               font=f, fill=col)
        shown["amount"] = new_str
        if difficulty == "hard":
            img = _recompress(img, 70)
        return img, f"amount {pay['amount_str']} -> {new_str}", shown

    if tamper == "utr_changed":
        new_utr = (_change_one_char(pay["utr"], rng, digits_only=True)
                   if difficulty == "subtle"
                   else "".join(rng.choice("0123456789") for _ in range(12)))
        while new_utr == pay["utr"]:
            new_utr = "".join(rng.choice("0123456789") for _ in range(12))
        _erase(d, boxes["utr"], card_fill)
        if difficulty == "easy":
            f, col, dx, dy = font("serif", 16), (26, 58, 138), 0, 0
        elif difficulty == "subtle":
            dx, dy, col = _subtle_style(rng)
            f = font("mono", 14)
        else:
            f, col, dx, dy = font("mono", 15), (17, 17, 17), 0, 0
        w = d.textlength(new_utr, font=f)
        d.text((boxes["utr"][2] - 4 - w + dx, boxes["utr"][1] + 2 + dy), new_utr, font=f, fill=col)
        shown["utr"] = new_utr
        if difficulty == "hard":
            img = _recompress(img, 70)
        return img, f"utr {pay['utr']} -> {new_utr}", shown

    if tamper == "name_changed":
        first = rng.choice([n for n in FIRST_NAMES if n not in pay["payee"]])
        last = rng.choice(LAST_NAMES)
        new_name = f"{first} {last}" if difficulty != "subtle" else _change_one_char(
            pay["payee"], rng)
        _erase(d, boxes["payee"], boxes["bg"])
        _erase(d, boxes["name_row"], card_fill)
        if difficulty == "easy":
            f, col, dx, dy = font("serif", 18), (26, 58, 138), 0, 0
        elif difficulty == "subtle":
            dx, dy, col = _subtle_style(rng)
            f = font("sans", 16)
        else:
            f, col, dx, dy = font("sans", 17), (17, 17, 17), 0, 0
        txt = f"Paid to {new_name}"
        w = d.textlength(txt, font=f)
        if boxes.get("payee_align") == "left":
            d.text((boxes.get("payee_draw_x", 24), boxes["payee"][1] + dy),
                   txt, font=f, fill=col)
        elif boxes.get("payee_align") == "right":
            d.text((boxes["payee"][2] - 4 - w, boxes["payee"][1] + dy),
                   txt, font=f, fill=col)
        else:  # centred
            d.text(((CANVAS_W - w) / 2 + dx, boxes["payee"][1] + dy), txt, font=f, fill=col)
        w2 = d.textlength(new_name, font=font("sans", 14))
        d.text((boxes["name_row"][2] - 4 - w2, boxes["name_row"][1] + 2 + dy), new_name,
               font=font("sans", 14), fill=DARK)
        shown["payee"] = new_name
        if difficulty == "hard":
            img = _recompress(img, 70)
        return img, f"name {pay['payee']} -> {new_name}", shown

    if tamper == "date_changed":
        orig = _parse_date(pay["date"])
        today = date.today()
        if difficulty == "subtle":
            new_dt = orig + timedelta(days=1)
            if new_dt > today:  # never produce a future date (v2 fix)
                new_dt = orig - timedelta(days=1)
            new_date = _fmt_date(new_dt)
        else:
            # Any past date in the last 365 days, different from orig.
            for _ in range(20):
                new_dt = today - timedelta(days=rng.randint(0, 364))
                if new_dt != orig:
                    break
            new_date = _fmt_date(new_dt)
        _erase(d, boxes["date"], card_fill)
        if difficulty == "easy":
            f, col, dx, dy = font("serif", 16), (26, 58, 138), 0, 0
        elif difficulty == "subtle":
            dx, dy, col = _subtle_style(rng)
            f = font("sans", 14)
        else:
            f, col, dx, dy = font("sans", 15), (17, 17, 17), 0, 0
        w = d.textlength(new_date, font=f)
        d.text((boxes["date"][2] - 4 - w + dx, boxes["date"][1] + 2 + dy), new_date, font=f, fill=col)
        shown["date"] = new_date
        if difficulty == "hard":
            img = _recompress(img, 70)
        return img, f"date {pay['date']} -> {new_date}", shown

    if tamper == "pasted_block":
        box = boxes["method_row"]
        if difficulty == "easy":
            bg, f, col = WHITE, font("serif", 15), DARK
        elif difficulty == "subtle":
            bg, f, col = (242, 242, 242), font("sans", 15), DARK
        else:
            bg, f, col = (244, 244, 244), font("sans", 14), DARK
        if boxes.get("card_is_white"):  # templates C/D card is white
            bg = {"easy": (235, 235, 235), "subtle": (252, 252, 252),
                  "hard": (250, 250, 250)}[difficulty]
        d.rectangle([28, box[1] - 4, CANVAS_W - 28, box[3] + 4], fill=bg)
        d.text((36, box[1]), "Payment method", font=font("sans", 14), fill=GREY)
        w = d.textlength("UPI", font=f)
        d.text((box[2] - 4 - w, box[1] + 1), "UPI", font=f, fill=col)
        if difficulty == "hard":
            img = _recompress(img, 70)
        return img, "pasted block over method row (mismatched bg/font)", shown

    if tamper == "recompressed":
        q = {"easy": 30, "subtle": 60, "hard": 80}[difficulty]
        return _recompress(img, q), f"whole image JPEG q={q}", shown

    raise ValueError(tamper)


def difficulty_for(rng):
    r = rng.random()
    if r < DIFFICULTY_MIX["easy"]:
        return "easy"
    if r < DIFFICULTY_MIX["easy"] + DIFFICULTY_MIX["subtle"]:
        return "subtle"
    return "hard"


def _train_augment(img, rng):
    """One random augmentation for a train-split image (v2).

    Exactly one of: JPEG re-save q30-95, small centre-crop resized
    back, or brightness/contrast jitter. Applied after tampering so
    the tamper artefacts themselves get the same treatment a real
    re-saved screenshot would have.
    """
    kind = rng.choice(["jpeg", "crop", "bright"])
    if kind == "jpeg":
        return _recompress(img, rng.randint(*TRAIN_AUG_JPEG_Q))
    if kind == "crop":
        s = rng.uniform(*TRAIN_AUG_CROP)
        w, h = img.size
        cw, ch = int(w * s), int(h * s)
        c = img.crop(((w - cw) // 2, (h - ch) // 2,
                      (w + cw) // 2, (h + ch) // 2))
        return c.resize((w, h))
    img = ImageEnhance.Brightness(img).enhance(
        rng.uniform(*TRAIN_AUG_BRIGHTNESS))
    return ImageEnhance.Contrast(img).enhance(
        rng.uniform(*TRAIN_AUG_CONTRAST))


def _split_counts(n, k):
    """Split n items into k near-equal parts that sum to n."""
    base, rem = divmod(n, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def generate():
    rng = random.Random(SEED)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(img, split_group, label, tamper, difficulty, template, pay,
            shown, note=""):
        rows.append({
            "split_group": split_group, "label": label, "tamper_type": tamper,
            "difficulty": difficulty, "template": template,
            "amount": pay["amount_str"], "amount_words": pay["amount_words"],
            "payee": pay["payee"], "utr": pay["utr"],
            "date": pay["date"], "time": pay["time"],
            "upi_id": pay["upi_id"],
            "shown_amount": shown.get("amount", pay["amount_str"]),
            "shown_utr": shown.get("utr", pay["utr"]),
            "shown_payee": shown.get("payee", pay["payee"]),
            "shown_date": shown.get("date", pay["date"]),
            "note": note, "_img": img,
        })

    # ---- main set: templates A, B and C, split evenly ----
    n_tmpl = len(TRAIN_TEMPLATES)
    for ti, tmpl in enumerate(TRAIN_TEMPLATES):
        for _ in range(_split_counts(N_GENUINE, n_tmpl)[ti]):
            pay = random_payment(rng)
            img, _ = render_base(pay, rng, tmpl)
            add(img, "main", "genuine", "none", "none", tmpl, pay, {})
        for tamper, n in N_TAMPERED_PER_TYPE.items():
            for _ in range(_split_counts(n, n_tmpl)[ti]):
                pay = random_payment(rng)
                img, boxes = render_base(pay, rng, tmpl)
                diff = difficulty_for(rng)
                img, note, shown = apply_tamper(img, pay, boxes, tamper, diff, rng)
                add(img, "main", "tampered", tamper, diff, tmpl, pay, shown, note)
        # Hard negatives: genuine images, JPEG re-compressed.
        for _ in range(_split_counts(N_RECOMPRESSED_GENUINE, n_tmpl)[ti]):
            pay = random_payment(rng)
            img, _ = render_base(pay, rng, tmpl)
            img = _recompress(img, rng.choice([50, 60, 70]))
            add(img, "main", "genuine", "none", "none", tmpl, pay, {},
                "recompressed genuine (hard negative)")

    # ---- unseen-layout set: template D only, test-only ----
    for _ in range(N_GEN_GENUINE):
        pay = random_payment(rng)
        img, _ = render_base(pay, rng, GEN_TEMPLATE)
        add(img, "gen", "genuine", "none", "none", GEN_TEMPLATE, pay, {})
    tamper_cycle = []
    for t, n in N_TAMPERED_PER_TYPE.items():
        tamper_cycle += [t] * max(1, round(N_GEN_TAMPERED * n / sum(N_TAMPERED_PER_TYPE.values())))
    tamper_cycle = tamper_cycle[:N_GEN_TAMPERED]
    for tamper in tamper_cycle:
        pay = random_payment(rng)
        img, boxes = render_base(pay, rng, GEN_TEMPLATE)
        diff = difficulty_for(rng)
        img, note, shown = apply_tamper(img, pay, boxes, tamper, diff, rng)
        add(img, "gen", "tampered", tamper, diff, GEN_TEMPLATE, pay, shown, note)

    # ---- stratified split for the main set ----
    rng.shuffle(rows)
    groups = {}
    for i, r in enumerate(rows):
        if r["split_group"] == "main":
            groups.setdefault((r["label"], r["tamper_type"], r["difficulty"],
                               r["template"]), []).append(i)
    split_of = {}
    for key, idxs in groups.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = max(1, round(n * SPLIT["test"]))
        n_val = max(1, round(n * SPLIT["val"]))
        for j, i in enumerate(idxs):
            split_of[i] = ("test" if j < n_test else
                           "val" if j < n_test + n_val else "train")
    for i, r in enumerate(rows):
        if r["split_group"] == "gen":
            split_of[i] = "gen_test"

    fieldnames = ["filename", "split", "label", "tamper_type", "difficulty",
                  "template", "amount", "amount_words", "payee", "utr",
                  "date", "time", "upi_id", "shown_amount", "shown_utr",
                  "shown_payee", "shown_date", "note"]
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(rows):
            split = split_of[i]
            fname = f"{split}/{r['label']}_{i:04d}.png"
            path = RAW_DIR / fname
            path.parent.mkdir(parents=True, exist_ok=True)
            img = r["_img"]
            # v2: train-split augmentation (never val/test/gen_test).
            if split == "train" and rng.random() < TRAIN_AUG_PROB:
                img = _train_augment(img, rng)
            img.save(path)
            w.writerow({k: r[k] for k in fieldnames if k in r} |
                       {"filename": fname, "split": split})

    print("total:", len(rows))
    print("split:", Counter(split_of.values()))
    print("label:", Counter(r["label"] for r in rows))
    print("tamper:", Counter(r["tamper_type"] for r in rows
                             if r["label"] == "tampered"))
    print("difficulty (tampered):",
          Counter(r["difficulty"] for r in rows if r["label"] == "tampered"))
    print("template:", Counter(r["template"] for r in rows))
    print("manifest:", MANIFEST)


if __name__ == "__main__":
    generate()
