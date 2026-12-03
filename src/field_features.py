"""v3 — field-local detection and within-image consistency.

The v2 failure, measured: absolute forensic signals shift by layout
(D genuine ELA mean 9.0 vs 5.4-6.1 on A/B/C), so a fusion rule
learned as "high ELA = tampered" misfires on every new layout, and
the whole-image CNN keys on layout instead of forgery. Two new
approaches, both layout-invariant BY CONSTRUCTION:

1. FIELD-LOCAL DETECTION. Fields are located with OCR word boxes
   (src/ocr.py + src/naming.py `_field_boxes_from_ocr`) — the same
   boxes available at inference, never the generator's boxes, so
   nothing in training uses information inference cannot see. Each
   field (amount / UTR / date / payee name / method row) is cropped
   separately, its background normalised to white (local background
   colour subtracted), and placed unscaled on a fixed 256x64 canvas
   — so layout position cannot leak, but absolute font size and ink
   colour survive (a crop is NOT resized to a fixed height, which
   would erase the size signal an easy tamper relies on). A small
   CNN scores each field crop (RGB grey + ELA grey channels); the
   receipt score is the max field score and the named field is the
   argmax. A recompressed image has NO tampered field (the edit is
   global), so field scores stay low there by design — the global
   forensic signal still handles `recompressed` in the fusion.

2. WITHIN-IMAGE CONSISTENCY. A tampered field should differ from
   the OTHER fields in the SAME receipt (font rendering, ELA, noise,
   edge sharpness, ink colour), while a genuine receipt's fields are
   consistent with each other. Every per-field forensic feature is
   therefore reported ONLY as a deviation from the receipt's own
   median field (and, for the four 14px card rows, from the row
   median) — absolute levels never enter the model, so a layout
   that shifts every field's ELA by +4 changes nothing. Two
   scorers: (a) an unsupervised outlier score — each field's
   deviation standardised by train-genuine scales, receipt score =
   max field score, no labels fitted at all; (b) a random forest
   over the deviation vector, trained on train (A/B/C) only.

What this CANNOT do (honest limit, built into the generator):
a subtle tamper changes exactly one character in the same font and
size and is saved as PNG — the redrawn glyph is pixel-identical in
style to a genuine glyph, so no pixel method, field-local or whole
image, can tell it from the original character. The only signals
for subtle tampers are the ink-colour variant (subtle redraws use
(18,18,18) instead of (0,0,0) half the time), the 1px-shift variant
(invisible to OCR boxes, which move with the text — so NOT used),
and the OCR cross-checks (amount-vs-words catches amount tampers
regardless of pixels). Subtle UTR/name/date tampers are therefore
expected to stay near chance on pixels alone; the report says so.
"""
import numpy as np
from PIL import Image

from src.features_ela import ela_image
from src.naming import _field_boxes_from_ocr
from src.ocr import ocr_fields_and_boxes

FIELDS = ["amount", "utr", "date", "name", "method"]
FIELD_TO_TAMPER = {
    "amount": "amount_changed",
    "utr": "utr_changed",
    "date": "date_changed",
    "name": "name_changed",
    "method": "pasted_block",
}
TAMPER_TO_FIELD = {v: k for k, v in FIELD_TO_TAMPER.items()}
# Per-field base forensic features (absolute — only ever used via
# deviations from the receipt median, never raw, in the consistency
# model; the field CNN uses the crop pixels, not these numbers).
BASE_FEATURES = [
    "ela_mean", "ela_std", "ela_p95", "ela_frac_high",
    "noise_std", "noise_mean_abs",
    "edge_mean", "edge_p95",
    "ink_frac", "ink_mean", "ink_std",
    "box_h", "box_w",
]
ROW_FIELDS = ["utr", "date", "name", "method"]
CROP_H, CROP_W = 64, 256


def get_field_boxes(img):
    """OCR field boxes: {field: (x0, y0, x1, y1)} + (fields, words).

    Same boxes at train and inference time. Fields OCR cannot
    locate are simply absent — callers must handle missing fields.
    """
    fields, word_boxes = ocr_fields_and_boxes(img)
    boxes = _field_boxes_from_ocr(word_boxes)
    return boxes, fields, word_boxes


def _image_arrays(img):
    """Grey / ELA-grey / noise-residual / gradient arrays, once per image."""
    img = img.convert("RGB")
    grey = np.asarray(img.convert("L"), dtype=np.float32)
    ela = np.asarray(ela_image(img), dtype=np.float32).mean(axis=2)
    from PIL import ImageFilter
    blurred = np.asarray(
        img.convert("L").filter(ImageFilter.GaussianBlur(radius=2)),
        dtype=np.float32)
    resid = np.abs(grey - blurred)
    gy, gx = np.gradient(grey)
    grad = np.abs(gx) + np.abs(gy)
    return grey, ela, resid, grad


def _region_stats(arr, box, pad=6):
    x0 = max(0, box[0] - pad)
    y0 = max(0, box[1] - pad)
    x1 = min(arr.shape[1], box[2] + pad)
    y1 = min(arr.shape[0], box[3] + pad)
    reg = arr[y0:y1, x0:x1]
    if reg.size == 0:
        return {"mean": 0.0, "std": 0.0, "p95": 0.0, "frac_high": 0.0}
    flat = reg.ravel()
    return {"mean": float(flat.mean()), "std": float(flat.std()),
            "p95": float(np.percentile(flat, 95)),
            "frac_high": float((flat > 40).mean())}


def field_base_features(img, boxes=None):
    """Per-field absolute forensic features + OCR fields.

    Returns (per_field, ocr_fields) where per_field is
    {field: {feature: value}} for fields OCR located.
    """
    if boxes is None:
        boxes, ocr_fields, _ = get_field_boxes(img)
    else:
        _, ocr_fields, _ = (None, {}, None)
        # Caller supplied boxes (e.g. from the OCR cache); OCR text
        # is filled in by the caller when needed.
    grey, ela, resid, grad = _image_arrays(img)
    per_field = {}
    for f, box in boxes.items():
        if f not in FIELDS:
            continue
        e = _region_stats(ela, box)
        n = _region_stats(resid, box)
        g = _region_stats(grad, box)
        x0 = max(0, box[0] - 6)
        y0 = max(0, box[1] - 6)
        x1 = min(grey.shape[1], box[2] + 6)
        y1 = min(grey.shape[0], box[3] + 6)
        greg = grey[y0:y1, x0:x1]
        ink = greg[greg < 140]
        per_field[f] = {
            "ela_mean": e["mean"], "ela_std": e["std"],
            "ela_p95": e["p95"], "ela_frac_high": e["frac_high"],
            "noise_std": n["std"], "noise_mean_abs": n["mean"],
            "edge_mean": g["mean"], "edge_p95": g["p95"],
            "ink_frac": float((greg < 140).mean()) if greg.size else 0.0,
            "ink_mean": float(ink.mean()) if ink.size else 255.0,
            "ink_std": float(ink.std()) if ink.size else 0.0,
            "box_h": float(box[3] - box[1]),
            "box_w": float(box[2] - box[0]),
        }
    return per_field, ocr_fields


def _median(vals):
    return float(np.median(vals)) if vals else 0.0


def consistency_vector(per_field):
    """Layout-invariant receipt vector from per-field features.

    For every field x feature: deviation from the receipt median
    (and, for row fields, deviation from the row median). Plus
    receipt-level spread (range/std) of each feature across fields.
    Missing fields contribute 0 deviation (no evidence either way).
    All values are deviations — no absolute level survives.
    """
    vec, names = [], []
    present = [f for f in FIELDS if f in per_field]
    for feat in BASE_FEATURES:
        vals = [per_field[f][feat] for f in present]
        med = _median(vals)
        row_vals = [per_field[f][feat] for f in ROW_FIELDS if f in per_field]
        row_med = _median(row_vals)
        for f in FIELDS:
            if f in per_field:
                dev = per_field[f][feat] - med
                if f in ROW_FIELDS:
                    dev_row = per_field[f][feat] - row_med
                else:
                    dev_row = dev
            else:
                dev, dev_row = 0.0, 0.0
            vec += [dev, dev_row]
            names += [f"{f}.{feat}.dev_med", f"{f}.{feat}.dev_row"]
        vec += [float(max(vals) - min(vals)) if vals else 0.0,
                float(np.std(vals)) if vals else 0.0]
        names += [f"receipt.{feat}.range", f"receipt.{feat}.std"]
    return np.array(vec, dtype=np.float32), names


def unsupervised_outlier(per_field, scales):
    """No-labels outlier score.

    scales: {(field, feature): (mean, std)} of the deviation-from-
    median on TRAIN genuine receipts. Each field's score is the
    mean |z| of its deviations; receipt score = max field score,
    suspect field = argmax. Returns (receipt_score, {field: score}).

    v3.1 fix: with fewer than 2 fields present there is nothing to
    compare a field against -- a single field's deviation from its
    own median is 0 by construction, and standardising that 0
    against train scales returns a meaningless non-zero score
    (on a real dark-mode receipt with only the UTR located it
    returned 1.777 and drove a false Tampered verdict). With <2
    fields the score is 0.0 for every field.
    """
    present = [f for f in FIELDS if f in per_field]
    if len(present) < 2:
        return 0.0, {f: 0.0 for f in FIELDS}
    field_scores = {}
    for f in FIELDS:
        if f not in per_field:
            field_scores[f] = 0.0
            continue
        present = [g for g in FIELDS if g in per_field]
        zs = []
        for feat in BASE_FEATURES:
            med = _median([per_field[g][feat] for g in present])
            dev = per_field[f][feat] - med
            mu, sd = scales.get((f, feat), (0.0, 1.0))
            zs.append(abs((dev - mu) / (sd if sd > 1e-6 else 1.0)))
        field_scores[f] = float(np.mean(zs))
    suspect = max(field_scores, key=field_scores.get)
    return float(field_scores[suspect]), field_scores


def crop_descriptors(crop):
    """(64, 256, 2) uint8 field crop -> ~69 float descriptors.

    The field classifier's input: ink colour/amount (subtle redraws
    use (18,18,18) ink vs genuine (0,0,0); easy tampers use blue
    serif ink), ink row/col profiles + a 4x8 ink grid (font weight
    and shape), ELA inside vs outside the ink, edge strength, and
    the ink bounding box (font size). The caller appends the field
    one-hot. Same descriptors the field model was trained on.
    """
    grey = crop[:, :, 0].astype(np.float32) / 255.0
    ela = crop[:, :, 1].astype(np.float32) / 255.0
    ink = grey < 0.55
    ink_frac = float(ink.mean())
    if ink.any():
        ink_px = grey[ink]
        ink_mean = float(ink_px.mean())
        ink_std = float(ink_px.std())
        rows = np.where(ink.any(axis=1))[0]
        cols = np.where(ink.any(axis=0))[0]
        ink_h = float(rows.max() - rows.min() + 1)
        ink_w = float(cols.max() - cols.min() + 1)
    else:
        ink_mean, ink_std, ink_h, ink_w = 1.0, 0.0, 0.0, 0.0
    row_prof = [float(ink[i * 8:(i + 1) * 8].mean()) for i in range(8)]
    col_prof = [float(ink[:, i * 16:(i + 1) * 16].mean()) for i in range(16)]
    grid = []
    for r in range(4):
        for c in range(8):
            grid.append(float(
                ink[r * 16:(r + 1) * 16, c * 32:(c + 1) * 32].mean()))
    ela_mean = float(ela.mean())
    ela_std = float(ela.std())
    ela_p95 = float(np.percentile(ela, 95))
    ela_frac = float((ela > 40 / 255).mean())
    ela_ink = float(ela[ink].mean()) if ink.any() else 0.0
    ela_bg = float(ela[~ink].mean()) if (~ink).any() else 0.0
    gx = np.abs(np.diff(grey, axis=1)).mean()
    gy = np.abs(np.diff(grey, axis=0)).mean()
    return np.array([ink_frac, ink_mean, ink_std, ink_h, ink_w,
                     ela_mean, ela_std, ela_p95, ela_frac, ela_ink,
                     ela_bg, float(gx), float(gy)] + row_prof + col_prof
                    + grid, dtype=np.float32)


def field_crop_array(img, ela_grey, box, pad=4):
    """One field crop -> (64, 256, 2) float32 array in [0, 1].

    Channel 0: background-normalised grey (local background colour
    subtracted so the background becomes white on every layout;
    ink colour and font shape survive). Channel 1: ELA grey.
    The crop is placed UNscaled on the canvas (centred) unless it
    is wider/taller than the canvas, when it is scaled down
    proportionally — so absolute font size is preserved.
    """
    img = img.convert("RGB")
    x0 = max(0, box[0] - pad)
    y0 = max(0, box[1] - pad)
    x1 = min(img.size[0], box[2] + pad)
    y1 = min(img.size[1], box[3] + pad)
    crop = img.crop((x0, y0, x1, y1))
    ela_crop = Image.fromarray(
        np.clip(ela_grey[y0:y1, x0:x1], 0, 255).astype(np.uint8))
    # Background colour: median of the four corner patches.
    arr = np.asarray(crop, dtype=np.float32)
    h, w, _ = arr.shape
    k = 5
    corners = np.concatenate([
        arr[:k, :k].reshape(-1, 3), arr[:k, -k:].reshape(-1, 3),
        arr[-k:, :k].reshape(-1, 3), arr[-k:, -k:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    norm = np.clip(arr - bg + 255.0, 0, 255)
    grey = Image.fromarray(norm.mean(axis=2).astype(np.uint8))
    # Scale down only if the crop does not fit the canvas.
    scale = min(1.0, (CROP_W - 8) / max(1, grey.size[0]),
                (CROP_H - 8) / max(1, grey.size[1]))
    if scale < 1.0:
        nw, nh = max(1, int(grey.size[0] * scale)), max(1, int(grey.size[1] * scale))
        grey = grey.resize((nw, nh), Image.LANCZOS)
        ela_crop = ela_crop.resize((nw, nh), Image.LANCZOS)
    canvas = np.ones((CROP_H, CROP_W, 2), dtype=np.float32)
    canvas[:, :, 1] = 0.0
    gh, gw = grey.size[1], grey.size[0]
    oy, ox = (CROP_H - gh) // 2, (CROP_W - gw) // 2
    canvas[oy:oy + gh, ox:ox + gw, 0] = \
        np.asarray(grey, dtype=np.float32) / 255.0
    canvas[oy:oy + gh, ox:ox + gw, 1] = \
        np.asarray(ela_crop, dtype=np.float32) / 255.0
    return canvas
