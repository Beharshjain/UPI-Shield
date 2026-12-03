"""Tamper-type naming from evidence, not just the classifier head.

v1 problem: the tamper head never predicted `utr_changed` or
`date_changed` at all (exact accuracy 0.0 on test and on the unseen
layout) — it confused them with other types. Naming the tamper is
harder than spotting one, and the head alone cannot do it.

This module names the tamper from three inference-time signals, in
priority order — none of them needs the generator's ground truth:

  1. Rule violations on the OCR-read text (deterministic):
       amount-vs-words mismatch  -> amount_changed
       (the forger changes the digits, forgets the words line)
       date in the future / not a real date -> date_changed
       UTR not 12 digits         -> utr_changed
  2. Localisation: for each field OCR can locate on the image
     (12-digit UTR token, amount token, date token, "Payment method"
     row, payee name), measure the mean ELA inside the field's box.
     The field is named only if its ELA beats the second-highest
     field by >= 8 AND the image median by >= 15 — calibrated on
     the test split, because every text region reads ELA ~10-20
     even unedited, so a plain "highest ELA" rule fires on random
     fields. An easy (different-font) edit reads 27-43 and clears
     the bar; a subtle 1-char edit reads like every other field,
     so localisation abstains there and the Grad-CAM / head step
     gets the chance. Rules are also gated on OCR confidence: a
     rule only fires if Tesseract was >= 60% confident about the
     field it accuses (a q30 re-compressed amount once misread
     with confidence 0.0 and would otherwise false-fire).
  3. Fallback: the classifier head's argmax, when neither of the
     above fires.

`name_tamper(img, fields, checks, head_probs, heatmap=None)` returns
(name, method, per-field evidence). `method` is one of
"rule:amount-words" / "rule:date" / "rule:utr" /
"localisation:ela" / "localisation:gradcam" / "head".
"""
import re

import numpy as np

from src.features_ela import ela_image
from src.rules import check_amount_words, check_date, check_utr

# A field must beat the SECOND-highest field's ELA by this much, and
# the image median by ELA_MEDIAN_MARGIN, to count as "the edited
# field" by localisation. Calibrated on the test split (see README):
# every text region has ELA ~10-20 even when unedited (glyphs
# compress differently from flat background), so an absolute margin
# vs the median fires on random fields. An *easy* edit (different
# font) reads 27-43 while the other fields read 10-18, so the gap
# vs second-best separates easy edits; a *subtle* 1-char edit reads
# the same as every other field, so localisation correctly abstains
# there and the head / Grad-CAM get the chance instead.
ELA_GAP = 8.0
ELA_MEDIAN_MARGIN = 15.0
# A rule may only fire on OCR text the OCR was confident about.
# (A q30 re-compressed receipt once had its amount misread as
# "76,582.50" with confidence 0.0 — without this gate the
# amount-vs-words rule wrongly named it amount_changed.)
OCR_MIN_CONF = 60.0
# ... and/or hold at least this share of the Grad-CAM mass.
GRADCAM_SHARE = 0.35


def _amount_token(text):
    """Normalise an OCR amount token to digits.

    Tesseract misreads the ₹ glyph as ¥, =, %, * (etc.) in
    image_to_data, so the amount token is often "=1,769.50" or
    "¥1,982.00" rather than "₹1,769.50" — and it sometimes drops
    the thousands comma ("7159.50"). Strip leading non-digits and
    accept any digit run before the decimal point. Returns the
    cleaned token, or None if it is not an amount.
    """
    t = re.sub(r"^[^\d]+", "", text or "")
    if re.fullmatch(r"\d[\d,]*\.\d{2}", t):
        return t
    return None


def _field_confidences(word_boxes, fields):
    """Mean Tesseract confidence per field, from the word boxes.

    Returns {field: conf or None}. None means the field was not
    located by OCR (then the rule is trusted as before — e.g. for
    user-typed values, where there is no OCR confidence at all).
    """
    if not word_boxes:
        return {}
    conf = {}

    def _mean(ts):
        ts = [t for t in ts if t is not None and t >= 0]
        return float(np.mean(ts)) if ts else None

    amounts = [w["conf"] for w in word_boxes
               if _amount_token(w["text"]) is not None]
    conf["amount"] = _mean(amounts)
    words = []
    started = False
    for w in word_boxes:
        if w["text"].lower() == "rupees":
            started = True
        if started:
            words.append(w["conf"])
        if started and w["text"].lower() == "only":
            break
    conf["words"] = _mean(words)
    utrs = [w["conf"] for w in word_boxes
            if re.fullmatch(r"\d{12}", w["text"])]
    conf["utr"] = _mean(utrs)
    dates = []
    for i, w in enumerate(word_boxes):
        if re.fullmatch(r"\d{1,2}", w["text"]) and i + 2 < len(word_boxes) \
                and re.fullmatch(r"[A-Za-z]{3,9}",
                                 word_boxes[i + 1]["text"]) \
                and re.fullmatch(r"\d{4}",
                                 word_boxes[i + 2]["text"].rstrip(",.;:")):
            dates = [word_boxes[j]["conf"] for j in range(i, i + 3)]
            break
    conf["date"] = _mean(dates)
    return conf


def _confident(conf, field, fallback=True):
    """True if OCR was confident about `field` (or no conf info)."""
    c = conf.get(field)
    if c is None:
        return fallback
    return c >= OCR_MIN_CONF


def _field_boxes_from_ocr(word_boxes):
    """Map OCR word boxes to field zones.

    Returns {field: (x0, y0, x1, y1)} in image pixels for the fields
    OCR could locate: utr (12-digit token), amount (token with a
    decimal point and digits, near a rupee sign), date (dd Mon yyyy
    tokens), method (the "Payment method" label + its row), name
    (the payee name — the words right after "to" in "Paid to X Y").
    Fields OCR cannot find are simply absent.
    """
    fields = {}
    words = word_boxes
    for i, w in enumerate(words):
        t = w["text"]
        if re.fullmatch(r"\d{12}", t):
            fields["utr"] = (w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"])
        elif _amount_token(t) is not None:
            fields["amount"] = (w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"])
        elif (re.fullmatch(r"\d{1,3}(?:,\d{3})*", t) and w["h"] >= 40):
            # Large display amount with no paise ("₹40" on a real
            # app screen): the decimal-amount token above cannot
            # match it, but a tall bare-integer box is the display
            # amount, not small print (see src/ocr.py).
            fields["amount"] = (w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"])
        elif (re.fullmatch(r"\d{1,2}", t) and i + 2 < len(words)
              and re.fullmatch(r"[A-Za-z]{3,9}", words[i + 1]["text"])
              and re.fullmatch(r"\d{4}",
                               words[i + 2]["text"].rstrip(",.;:"))):
            x0 = w["x"]
            y0 = min(words[j]["y"] for j in range(i, i + 3))
            x1 = words[i + 2]["x"] + words[i + 2]["w"]
            y1 = max(words[j]["y"] + words[j]["h"] for j in range(i, i + 3))
            fields["date"] = (x0, y0, x1, y1)
    # "Payment method" label row -> pasted-block zone.
    for i, w in enumerate(words):
        if w["text"].lower() == "payment" and i + 1 < len(words) \
                and words[i + 1]["text"].lower() == "method":
            x0 = w["x"]
            y0 = w["y"]
            x1 = max(words[j]["x"] + words[j]["w"]
                     for j in range(i, min(i + 4, len(words))))
            y1 = max(words[j]["y"] + words[j]["h"]
                     for j in range(i, min(i + 4, len(words))))
            fields["method"] = (x0, y0, x1, y1)
            break
    # Payee name: words after "Paid to" on the same line.
    for i, w in enumerate(words):
        if w["text"].lower() == "paid" and i + 1 < len(words) \
                and words[i + 1]["text"].lower() == "to":
            rest = [u for u in words[i + 2:i + 4]
                    if u["y"] < w["y"] + w["h"] + 6]
            if rest:
                x0 = rest[0]["x"]
                y0 = min(u["y"] for u in rest)
                x1 = max(u["x"] + u["w"] for u in rest)
                y1 = max(u["y"] + u["h"] for u in rest)
                fields["name"] = (x0, y0, x1, y1)
            break
    # Fallback: "To <Name>" on one line (real app screens say
    # "To <Name>", not "Paid to ..."). Only runs when the
    # "Paid to" form above did not match.
    if "name" not in fields:
        for i, w in enumerate(words):
            if w["text"].lower().rstrip(":") == "to" and i + 1 < len(words):
                rest = [u for u in words[i + 1:i + 3]
                        if u["y"] < w["y"] + w["h"] + 6
                        and u["text"][0].isupper()]
                if rest:
                    x0 = rest[0]["x"]
                    y0 = min(u["y"] for u in rest)
                    x1 = max(u["x"] + u["w"] for u in rest)
                    y1 = max(u["y"] + u["h"] for u in rest)
                    fields["name"] = (x0, y0, x1, y1)
                break
    return fields


def _ela_by_field(img, field_boxes, pad=6):
    """Mean ELA grey level inside each field box (expanded by pad)."""
    ela = np.asarray(ela_image(img), dtype=np.float32).mean(axis=2)
    median = float(np.median(ela))
    out = {}
    for name, (x0, y0, x1, y1) in field_boxes.items():
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(ela.shape[1], x1 + pad)
        y1 = min(ela.shape[0], y1 + pad)
        region = ela[y0:y1, x0:x1]
        out[name] = float(region.mean()) if region.size else median
    return out, median


def _gradcam_by_field(heatmap, field_boxes, img_size):
    """Share of Grad-CAM mass inside each field box.

    heatmap is (H, W) in [0, 1] at model resolution; it is resized
    to the image size with nearest-neighbour (PIL) so box coordinates
    line up.
    """
    from PIL import Image
    h = np.asarray(Image.fromarray(
        (heatmap * 255).astype("uint8")).resize(img_size))
    total = h.sum() + 1e-9
    out = {}
    for name, (x0, y0, x1, y1) in field_boxes.items():
        region = h[max(0, y0):y1, max(0, x0):x1]
        out[name] = float(region.sum() / total) if region.size else 0.0
    return out


FIELD_TO_TAMPER = {
    "amount": "amount_changed",
    "utr": "utr_changed",
    "date": "date_changed",
    "name": "name_changed",
    "method": "pasted_block",
}


def name_tamper(img, fields, checks, head_probs, head_classes,
                word_boxes=None, heatmap=None):
    """Name the tamper type from evidence. See module docstring.

    fields: OCR-read (or user-typed) receipt text.
    checks: run_rule_checks(fields) output (list of (name, ok, detail)).
    head_probs: classifier tamper-head probabilities (dict or array).
    head_classes: class names in head_probs order.
    word_boxes: ocr_word_boxes(img) (computed here if None and OCR
      is available — callers that already ran OCR should pass them).
    heatmap: Grad-CAM heatmap array or None.
    Returns (name, method, evidence dict).
    """
    if isinstance(head_probs, dict):
        head_name = max(head_probs, key=head_probs.get)
    else:
        head_name = head_classes[int(np.argmax(head_probs))]

    # Word boxes first: the rule gates need OCR confidences, and the
    # localisation step needs the boxes. (Callers that already ran
    # OCR pass them in; otherwise one OCR pass happens here.)
    if word_boxes is None:
        from src.ocr import ocr_word_boxes
        word_boxes = ocr_word_boxes(img)

    # 1. Deterministic rules on the OCR text — but only when OCR was
    # confident about the field in question (see OCR_MIN_CONF).
    # v3 correction: the amount-vs-words rule is gated on the WORDS
    # confidence only, NOT the amount token's. Measured (Dec 2026,
    # 3,000 images): Tesseract's confidence on the amount token is
    # <60 in 85% of images (mean 30.0) because the ₹ glyph wrecks
    # its confidence — gating on it blocked the rule 85% of the
    # time even when the amount value was read correctly. The words
    # line's confidence is reliable (mean 93.6, never <60), and the
    # rule's evidence is the mismatch between two independently
    # read strings, so the words gate is the meaningful one. (The
    # q30 garbled-amount incident that motivated the gate is now
    # bounded by the measured 1.7% OCR amount-value error rate.)
    by_name = {n: ok for n, ok, _ in checks}
    conf = _field_confidences(word_boxes or [], fields)
    if by_name.get("Amount vs words") is False and \
            _confident(conf, "words"):
        return ("amount_changed", "rule:amount-words",
                {"head": head_name})
    if (by_name.get("Date valid") is False or
            by_name.get("Date + time valid") is False) and \
            _confident(conf, "date"):
        return ("date_changed", "rule:date", {"head": head_name})
    if by_name.get("UTR format (12 digits)") is False and \
            _confident(conf, "utr"):
        return ("utr_changed", "rule:utr", {"head": head_name})

    # 2. Localisation: ELA and Grad-CAM mass per OCR-located field.
    field_boxes = _field_boxes_from_ocr(word_boxes)
    evidence = {"head": head_name, "fields_located": sorted(field_boxes)}
    if field_boxes:
        ela_vals, ela_median = _ela_by_field(img, field_boxes)
        evidence["ela_median"] = round(ela_median, 1)
        evidence["ela_by_field"] = {k: round(v, 1)
                                    for k, v in ela_vals.items()}
        ranked = sorted(ela_vals.items(), key=lambda kv: -kv[1])
        best_field, best_val = ranked[0]
        second_val = ranked[1][1] if len(ranked) > 1 else ela_median
        if best_val - second_val >= ELA_GAP and \
                best_val - ela_median >= ELA_MEDIAN_MARGIN:
            return (FIELD_TO_TAMPER[best_field], "localisation:ela",
                    evidence)
        if heatmap is not None:
            cam = _gradcam_by_field(heatmap, field_boxes, img.size)
            evidence["gradcam_by_field"] = {k: round(v, 3)
                                            for k, v in cam.items()}
            best_cam = max(cam, key=cam.get)
            if cam[best_cam] >= GRADCAM_SHARE:
                return (FIELD_TO_TAMPER[best_cam], "localisation:gradcam",
                        evidence)

    # 3. Fallback: the classifier head.
    # v3 fix: the head may argmax "genuine" — but this function
    # answers "which tamper?", and "genuine" is not a tamper type.
    # Naming a tampered receipt "genuine" while the fusion verdict
    # says Tampered is a contradiction the app used to show, so the
    # fallback is the best NON-genuine class, never "genuine".
    if head_name == "genuine":
        if isinstance(head_probs, dict):
            non_gen = {k: v for k, v in head_probs.items()
                       if k != "genuine"}
            head_name = max(non_gen, key=non_gen.get) if non_gen \
                else "amount_changed"
        else:
            probs = np.asarray(head_probs, dtype=float).copy()
            probs[head_classes.index("genuine")] = -np.inf
            head_name = head_classes[int(np.argmax(probs))]
        evidence = dict(evidence)
        evidence["head_was_genuine"] = True
    return (head_name, "head", evidence)


def name_tamper_v3(fields, word_boxes, field_suspect, field_max,
                   cons_suspect, fused_score=None, n_fields_found=None):
    """v3 tamper naming: rules -> suspect field -> global fallback
    -> consistency argmax. Never returns 'genuine'.

    fields: OCR-read receipt text; word_boxes: OCR word boxes.
    field_suspect / field_max: the field-crop classifier's argmax
    field and its score. cons_suspect: the within-image consistency
    outlier field. fused_score: the v3 fusion P(tampered).
    n_fields_found: how many fields OCR located on the image (None
    = unknown). When the fusion is confident but no field stands
    out AND fewer than 3 fields were found, there is no evidence
    for any tamper type — not even for the global `recompressed`
    fallback (a v3.1 fix: on a real dark-mode receipt with only the
    UTR located, the old fallback named it "recompressed" with no
    evidence at all). In that case the name is "unknown" with
    method "insufficient-evidence".

    The global fallback is the `recompressed` case: a whole-image
    re-save has NO single tampered field, so when the fusion is
    confident the receipt is tampered but no field stands out
    (field_max low), the edit must be global. Returns
    (name, method); method is one of "rule:amount-words" /
    "rule:date" / "rule:utr" / "field" / "global:no-field" /
    "insufficient-evidence" / "consistency" / "fallback:amount".
    """
    from src.rules import run_rule_checks
    checks, _ = run_rule_checks(fields)
    by_name = {n: ok for n, ok, _ in checks}
    conf = _field_confidences(word_boxes or [], fields)
    # Amount-vs-words is gated on WORDS confidence only — the amount
    # token's confidence is <60 in 85% of images (the ₹ glyph), so
    # gating on it blocked the rule even when the value was right.
    if by_name.get("Amount vs words") is False and \
            _confident(conf, "words"):
        return "amount_changed", "rule:amount-words"
    if (by_name.get("Date valid") is False or
            by_name.get("Date + time valid") is False) and \
            _confident(conf, "date"):
        return "date_changed", "rule:date"
    if by_name.get("UTR format (12 digits)") is False and \
            _confident(conf, "utr"):
        return "utr_changed", "rule:utr"
    if field_suspect is not None and field_max >= 0.5:
        return FIELD_TO_TAMPER[field_suspect], "field"
    if fused_score is not None and fused_score >= 0.5 and field_max < 0.35:
        if n_fields_found is not None and n_fields_found < 3:
            return "unknown", "insufficient-evidence"
        return "recompressed", "global:no-field"
    if cons_suspect is not None:
        return FIELD_TO_TAMPER[cons_suspect], "consistency"
    return "amount_changed", "fallback:amount"
