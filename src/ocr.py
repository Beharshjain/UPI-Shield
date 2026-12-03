"""OCR for receipts — Tesseract when available, honest otherwise.

The OCR cross-check reads the amount, UTR, date, time, words line and
UPI ID off the image with Tesseract (full-image OCR, regex search for
each field) and hands the text to src/rules.py. That is the only way
the amount-vs-words check can run without the user typing values.

If Tesseract is not installed in the environment, this module reports
``available: False`` and the app falls back to manual entry: the user
types the amount / UTR / date they can see, and the same rule checks
run on those values. The OCR accuracy on the test set is reported
only when OCR actually ran — never from the generator's ground truth,
which would be pretending to read the image.
"""
import re
import shutil

import numpy as np
from PIL import Image, ImageOps

OCR_AVAILABLE = shutil.which("tesseract") is not None

# A receipt whose mean grey level is below this is treated as
# dark-mode (light text on a dark background). Only dark images get
# the extra OCR passes below — light synthetic renders are
# unaffected, so the v3 evaluation numbers do not move.
DARK_MEAN_GREY = 100.0
# A bare-integer amount token only counts as the display amount if
# its box is this tall: the big "₹40" on a real app screen is
# ~70 px tall, while ordinary receipt text (dates, IDs, small
# amounts) is ~14-25 px. This keeps a stray "40" in small print
# from being read as the amount.
LARGE_AMOUNT_MIN_H = 40


def _mean_grey(image):
    return float(np.asarray(image.convert("L"), dtype=np.float32).mean())


def _fields_from_word_boxes(boxes):
    """Same field regexes as ocr_fields, run over word boxes.

    Also accepts a large display amount: a bare integer (no paise)
    in a tall box, e.g. the big "₹40" on a real payment screen,
    which the decimal-amount regex cannot match.
    """
    text = " ".join(b["text"] for b in boxes)
    fields = {}
    m = re.search(r"\b(\d{12})\b", text)
    if m:
        fields["utr"] = m.group(1)
    m = re.search(r"[₹Rs]*\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2}))", text)
    if m:
        fields["amount"] = m.group(1)
    else:
        big = [b for b in boxes
               if re.fullmatch(r"\d{1,3}(?:,\d{3})*", b["text"] or "")
               and b["h"] >= LARGE_AMOUNT_MIN_H]
        if big:
            fields["amount"] = max(big, key=lambda b: b["h"])["text"]
    m = re.search(r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})", text)
    if m:
        fields["date"] = m.group(1)
    m = re.search(r"\b([01]\d|2[0-3]):[0-5]\d\b", text)
    if m:
        fields["time"] = m.group(0)
    m = re.search(r"Rupees\s+([A-Za-z ]+?)\s+Only", text, re.IGNORECASE)
    if m:
        fields["words"] = f"Rupees {m.group(1)} Only"
    m = re.search(r"([a-z0-9._\-]+@[a-z]+)", text.lower())
    if m:
        fields["upi_id"] = m.group(1)
    return fields


def _merge_word_boxes(base, extra):
    """Merge an extra OCR pass into the base word list.

    A word from the extra pass is added only if no base word already
    covers the same place (same text with centre within 10 px, or
    box overlap > 0.5). When the same word is found twice, the
    higher-confidence copy wins. Returns (merged, n_added).
    """
    merged = list(base)
    added = 0
    for w in extra:
        cx, cy = w["x"] + w["w"] / 2, w["y"] + w["h"] / 2
        dup = None
        for b in merged:
            bcx, bcy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
            # NOTE: each dimension is clamped at 0 first — without
            # the clamp, two boxes that miss in BOTH dimensions give
            # a negative x negative = positive "overlap" and every
            # word falsely matches an unrelated one (found Dec 2026:
            # the merge scrambled the word list).
            overlap = max(0, min(w["x"] + w["w"], b["x"] + b["w"])
                          - max(w["x"], b["x"])) * \
                      max(0, min(w["y"] + w["h"], b["y"] + b["h"])
                          - max(w["y"], b["y"]))
            area = max(w["w"] * w["h"], b["w"] * b["h"], 1)
            if (w["text"] == b["text"] and abs(cx - bcx) < 10
                    and abs(cy - bcy) < 10) or overlap / area > 0.5:
                dup = b
                break
        if dup is None:
            merged.append(w)
            added += 1
        elif w.get("conf", -1) > dup.get("conf", -1):
            merged[merged.index(dup)] = w
    return merged, added


def ocr_word_boxes(image, config=None):
    """OCR word boxes: list of dicts {text, x, y, w, h, conf}.

    Used by src/naming.py to locate fields (UTR digits, amount,
    date) on the image so ELA / Grad-CAM mass can be measured per
    field. Returns [] when Tesseract is unavailable.
    `config` is an optional Tesseract config string (e.g. a PSM);
    the default pass uses Tesseract's default page segmentation.
    """
    if not OCR_AVAILABLE:
        return []
    try:
        import pytesseract
    except ImportError:
        return []
    try:
        kwargs = {"output_type": pytesseract.Output.DICT}
        if config:
            kwargs["config"] = config
        data = pytesseract.image_to_data(image, **kwargs)
    except Exception:  # noqa: BLE001 - report empty, don't crash
        return []
    boxes = []
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        boxes.append({
            "text": text,
            "x": int(data["left"][i]), "y": int(data["top"][i]),
            "w": int(data["width"][i]), "h": int(data["height"][i]),
            "conf": conf,
        })
    return boxes


def ocr_fields_and_boxes_ex(image):
    """One Tesseract pass returning (fields, word_boxes, info).

    Same field regexes as ocr_fields, but run over the words from
    image_to_data instead of a second image_to_string call, so
    evaluation (which needs both the text and the word positions for
    tamper localisation) pays for one OCR pass per image, not two.
    Returns ({}, [], info) when Tesseract is unavailable.

    Dark-mode handling (measured Dec 2026 on a real dark-mode
    Google Pay receipt, mean grey 27.8): Tesseract reads dark text
    fine — the plain inverted pass returns the *identical* 48 words,
    so inversion alone adds nothing. What the standard pass misses
    on such a screen is the big display amount ("₹40" produces no
    word at all under the default page segmentation), so when the
    image is dark AND no amount was found, a second-chance
    PSM-11 (sparse text) pass runs and its words are merged in; on
    that receipt it recovers the "40" token (box 148x72 px, conf
    27). `info` reports the primary pass separately from the
    recovered fields, because the layout guard in src/predict.py
    judges recognition on the primary pass only:
    {"dark": bool, "mean_grey": float, "primary_fields": [...],
     "primary_n_boxes": int, "inverted_extra_words": int,
     "second_chance_amount": str|None}.
    Light images take only the standard pass, so synthetic
    evaluation is unaffected.
    """
    image = image.convert("RGB")
    boxes = ocr_word_boxes(image)
    info = {"dark": False, "mean_grey": round(_mean_grey(image), 1),
            "primary_fields": [], "primary_n_boxes": 0,
            "inverted_extra_words": 0, "second_chance_amount": None}
    if not boxes:
        return {}, [], info
    primary_fields = _fields_from_word_boxes(boxes)
    info["primary_fields"] = sorted(primary_fields)
    from src.naming import _field_boxes_from_ocr
    info["primary_n_boxes"] = len(_field_boxes_from_ocr(boxes))
    if _mean_grey(image) < DARK_MEAN_GREY:
        info["dark"] = True
        inv_boxes = ocr_word_boxes(ImageOps.invert(image))
        boxes, added = _merge_word_boxes(boxes, inv_boxes)
        info["inverted_extra_words"] = added
        fields = _fields_from_word_boxes(boxes)
        if "amount" not in fields:
            psm_boxes = ocr_word_boxes(image, config="--psm 11")
            boxes, _ = _merge_word_boxes(boxes, psm_boxes)
            fields = _fields_from_word_boxes(boxes)
            if "amount" in fields:
                info["second_chance_amount"] = fields["amount"]
        return fields, boxes, info
    return primary_fields, boxes, info


def ocr_fields_and_boxes(image):
    """One Tesseract pass returning (fields, word_boxes).

    Same field regexes as ocr_fields, but run over the words from
    image_to_data instead of a second image_to_string call, so
    evaluation (which needs both the text and the word positions for
    tamper localisation) pays for one OCR pass per image, not two.
    Returns ({}, []) when Tesseract is unavailable.
    """
    fields, boxes, _ = ocr_fields_and_boxes_ex(image)
    return fields, boxes


def ocr_fields(image):
    """Run Tesseract over a PIL image; return (fields, status).

    fields: dict with any of utr, amount, words, date, time, upi_id
    found by regex. status: human-readable note (e.g. OCR unavailable).
    """
    if not OCR_AVAILABLE:
        return {}, "OCR not available in this environment (tesseract not installed)"
    try:
        import pytesseract
    except ImportError:
        return {}, "pytesseract not installed"
    try:
        text = pytesseract.image_to_string(image)
    except Exception as exc:  # noqa: BLE001 - report, don't crash the app
        return {}, f"OCR failed: {exc}"
    fields = {}
    m = re.search(r"\b(\d{12})\b", text)
    if m:
        fields["utr"] = m.group(1)
    m = re.search(r"[₹Rs]*\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2}))", text)
    if m:
        fields["amount"] = m.group(1)
    m = re.search(r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})", text)
    if m:
        fields["date"] = m.group(1)
    m = re.search(r"\b([01]\d|2[0-3]):[0-5]\d\b", text)
    if m:
        fields["time"] = m.group(0)
    m = re.search(r"Rupees\s+([A-Za-z ]+?)\s+Only", text, re.IGNORECASE)
    if m:
        fields["words"] = f"Rupees {m.group(1)} Only"
    m = re.search(r"([a-z0-9._\-]+@[a-z]+)", text.lower())
    if m:
        fields["upi_id"] = m.group(1)
    return fields, f"OCR read {len(fields)} field(s) from the image"
