"""Full prediction — v3 (field-local + within-image consistency).

Pipeline for one image (no TensorFlow — the v3 models are random
forests over field descriptors):
  1. OCR (Tesseract) locates the fields (amount / UTR / date /
     payee name / method row) and reads their text.
  2. Field classifier: each field crop (background normalised,
     unscaled on a fixed canvas) is summarised into descriptors
     and scored — P(this field was re-typed). Receipt score =
     max field score; suspect field = argmax.
  3. Within-image consistency: per-field forensic features as
     deviations from the receipt's own median field -> a random
     forest score, plus an unsupervised outlier score. v3.1 gate:
     with fewer than 3 fields located the consistency scores are
     forced to 0 (a single field compared against its own median
     returns a meaningless non-zero score — on a real dark-mode
     receipt it returned 1.777 and drove a false Tampered verdict).
  4. Global forensic features (ELA / block / noise / DCT) + rule
     checks on the OCR text (amount vs words, UTR format, date).
  5. Fusion random forest over [field_max, field_top2mean,
     consistency scores, forensic stats, rule flags] -> fused
     score, with the Uncertain band (below 0.35 Genuine, above
     0.65 Tampered).
  6. Layout guard (v3.1): if the *primary* OCR pass located fewer
     than 3 fields, or no amount at all, the receipt's layout is
     not recognised and the verdict is forced to Uncertain with an
     explicit guard flag — never a confident Genuine/Tampered.
     A real dark-mode Google Pay receipt (1 field located on the
     primary pass) used to be called "Likely Tampered" at 0.85;
     with the guard it is Uncertain and the app says why.
  7. Tamper naming (src/naming.py:name_tamper_v3): rules, then the
     suspect field, then the global fallback (no field stands out
     -> recompressed, unless fewer than 3 fields were found, when
     the name is "unknown" / insufficient-evidence), then the
     consistency outlier field. Never "genuine".

The v2 whole-image CNN pipeline (frozen MobileNetV2 + fusion) is
kept in src/evaluate.py / src/train.py for comparison, and its
helpers below (get_model, model_inputs, FEATURE_ORDER) are kept so
that module still imports. The app and API use this v3 pipeline.

Nothing here is a forensic guarantee: see README "Threat model".
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    CONSISTENCY_V3_PATH, FIELD_MODEL_V3_PATH, FUSION_HIGH, FUSION_LOW,
    FUSION_PATH, FUSION_V3_PATH, MODEL_PATH,
)
from src.features_ela import ela_image  # noqa: E402
from src.field_features import (  # noqa: E402
    FIELDS, consistency_vector, crop_descriptors, field_base_features,
    field_crop_array, unsupervised_outlier)
from src.forensics import FORENSIC_FEATURES, forensic_features  # noqa: E402
from src.naming import _field_boxes_from_ocr, name_tamper_v3  # noqa: E402
from src.ocr import OCR_AVAILABLE, ocr_fields_and_boxes_ex  # noqa: E402
from src.rules import run_rule_checks  # noqa: E402


def load_image(path):
    """PIL open (local copy so this module stays TensorFlow-free;
    src/model.py's version is identical)."""
    return Image.open(path).convert("RGB")

# Feature order for the v2 stacking model — kept for
# src/evaluate.py, which still evaluates the v2 models.
FEATURE_ORDER = (
    ["cnn_tamper_prob"]
    + [f"tamper_p_{c}" for c in
       ["genuine", "amount_changed", "utr_changed", "name_changed",
        "date_changed", "pasted_block", "recompressed"]]
    + FORENSIC_FEATURES
    + ["rule_violations", "rule_checked"]
)
# Feature order for the v3 fusion model — must match
# scripts/evaluate_v3.py exactly.
FEATURE_ORDER_V3 = (
    ["field_max", "field_top2mean", "cons_un", "cons_rf"]
    + FORENSIC_FEATURES
    + ["rule_violations", "rule_checked"]
)

_model = None
_fusion = None
_field_model = None
_consistency = None


def get_model():
    """v2 Keras model (kept for src/evaluate.py / comparison)."""
    global _model
    if _model is None:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def get_fusion():
    """v3 fusion random forest (the shipped model)."""
    global _fusion
    if _fusion is None and FUSION_V3_PATH.exists():
        _fusion = joblib.load(FUSION_V3_PATH)
    return _fusion


def get_field_model():
    global _field_model
    if _field_model is None and FIELD_MODEL_V3_PATH.exists():
        _field_model = joblib.load(FIELD_MODEL_V3_PATH)
    return _field_model


def get_consistency():
    """Returns (consistency RF, train-genuine deviation scales)."""
    global _consistency
    if _consistency is None and CONSISTENCY_V3_PATH.exists():
        d = joblib.load(CONSISTENCY_V3_PATH)
        _consistency = (d["rf"], d["scales"])
    return _consistency


def verdict_from_score(score):
    if score < FUSION_LOW:
        return "Likely Genuine"
    if score > FUSION_HIGH:
        return "Likely Tampered"
    return "Uncertain — manual check"


def model_inputs(model, img):
    """v2 helper (kept for src/evaluate.py): preprocessed inputs
    for the v2 Keras model."""
    from src.model import preprocess_pil
    arr = preprocess_pil(img)
    if len(model.inputs) == 2:
        return [arr, preprocess_pil(ela_image(img))]
    return arr


def highlight_suspect_field(img, field_boxes, suspect):
    """Copy of the receipt with the suspect field boxed in red.

    The v3 replacement for the v2 Grad-CAM view: instead of a
    whole-image heatmap, the app shows exactly which field the
    field classifier flagged.
    """
    out = img.convert("RGB").copy()
    if not suspect or suspect not in field_boxes:
        return out
    d = ImageDraw.Draw(out)
    x0, y0, x1, y1 = field_boxes[suspect]
    d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4],
                outline=(220, 30, 30), width=3)
    d.text((x0 - 4, max(0, y0 - 18)), f"suspect: {suspect}",
           fill=(220, 30, 30))
    return out


def predict_image(img, fields=None, use_ocr=True):
    """img: PIL image. fields: optional dict of receipt text
    (overrides OCR text for the rule checks, but OCR still runs
    for the field boxes unless use_ocr is False).

    Returns a dict with field scores, consistency scores, forensic
    stats, rules, fusion score, verdict and tamper naming. When OCR
    is unavailable or skipped, field/consistency scores are 0 and
    the result says so — the fusion still runs on forensic + rules.
    """
    img = img.convert("RGB")
    fields = dict(fields) if fields else None
    word_boxes = []
    ocr_status = ""
    ocr_info = {"dark": False, "mean_grey": None, "primary_fields": [],
                "primary_n_boxes": 0, "inverted_extra_words": 0,
                "second_chance_amount": None}
    if use_ocr:
        ocr_fields, word_boxes, ocr_info = ocr_fields_and_boxes_ex(img)
        if fields is None:
            fields = ocr_fields
        ocr_status = (f"OCR read {len(ocr_fields)} field(s) from the image"
                      if ocr_fields else "OCR read no fields from the image")
    field_boxes = _field_boxes_from_ocr(word_boxes) if word_boxes else {}

    # ---- field classifier ----
    field_model = get_field_model()
    from src.features_ela import ela_image as _ela
    ela_grey = np.asarray(_ela(img), dtype=np.float32).mean(axis=2)
    field_scores = {}
    if field_boxes and field_model is not None:
        descs, order = [], []
        for f in FIELDS:
            if f not in field_boxes:
                continue
            arr = field_crop_array(img, ela_grey,
                                   tuple(field_boxes[f]))
            desc = crop_descriptors((arr * 255).astype(np.uint8))
            onehot = np.zeros(len(FIELDS), dtype=np.float32)
            onehot[FIELDS.index(f)] = 1.0
            descs.append(np.concatenate([desc, onehot]))
            order.append(f)
        probs = field_model.predict_proba(np.stack(descs))[:, 1]
        field_scores = {f: float(p) for f, p in zip(order, probs)}
    if field_scores:
        suspect = max(field_scores, key=field_scores.get)
        field_max = float(field_scores[suspect])
        top2 = sorted(field_scores.values(), reverse=True)[:2]
        field_top2mean = float(np.mean(top2))
    else:
        suspect, field_max, field_top2mean = None, 0.0, 0.0

    # ---- within-image consistency ----
    # v3.1 gate: consistency is a *comparison between fields*. With
    # fewer than 3 fields located there is nothing to compare
    # against, so the scores are forced to 0 (neutral) instead of
    # letting a degenerate single-field score drive the fusion.
    # (src/field_features.unsupervised_outlier also returns 0.0
    # with <2 fields; the gate here covers the RF score too, and
    # both are reported via the consistency_disabled flag.)
    per_field, _ = field_base_features(
        img, boxes={k: tuple(v) for k, v in field_boxes.items()})
    n_cons_fields = len(per_field)
    consistency_disabled = n_cons_fields < 3
    cons = get_consistency()
    if per_field and cons is not None and not consistency_disabled:
        cons_rf, scales = cons
        vec, _ = consistency_vector(per_field)
        cons_rf_score = float(cons_rf.predict_proba([vec])[0][1])
        cons_un, cons_field_scores = unsupervised_outlier(per_field, scales)
        cons_suspect = max(cons_field_scores, key=cons_field_scores.get)
    else:
        cons_rf_score, cons_un, cons_suspect = 0.0, 0.0, None

    # ---- global forensic + rules ----
    feats = forensic_features(img)
    checks, violations = run_rule_checks(fields or {})
    checked = sum(1 for _, ok, _ in checks if ok is not None)

    # ---- fusion ----
    feature_vec = [field_max, field_top2mean, cons_un, cons_rf_score] + \
        [feats[k] for k in FORENSIC_FEATURES] + \
        [float(violations), float(checked)]
    fusion = get_fusion()
    fused_score_raw = float(fusion.predict_proba([feature_vec])[0][1]) \
        if fusion is not None else field_max
    fused_score = fused_score_raw
    verdict = verdict_from_score(fused_score)

    # ---- layout guard (v3.1) ----
    # Judged on the PRIMARY OCR pass only: how many fields the
    # standard pipeline located, and whether it found an amount at
    # all. A receipt whose layout the pipeline does not recognise
    # (a real dark-mode app screen: 1 field on the primary pass)
    # must never get a confident verdict — the fusion score on such
    # an image is meaningless, so the verdict is forced to
    # Uncertain, the displayed score is neutralised to 0.50 (the
    # raw score is kept as fused_score_raw for transparency), and
    # the tamper name is "unknown". The guard does not fire on the
    # synthetic layouts (primary pass locates 4-5 fields including
    # the amount), so v3 metrics are unaffected.
    primary_n_boxes = int(ocr_info.get("primary_n_boxes", 0)) if use_ocr \
        else len(field_boxes)
    primary_fields = ocr_info.get("primary_fields", []) if use_ocr else \
        list((fields or {}).keys())
    amount_found_primary = "amount" in primary_fields
    guard_reasons = []
    # The guard only applies when OCR actually ran: if Tesseract is
    # not installed, the app falls back to manual entry and there
    # is no OCR pass to judge recognition by — the old
    # forensics+rules verdict stands there instead.
    ocr_attempted = bool(use_ocr and OCR_AVAILABLE)
    if ocr_attempted and primary_n_boxes < 3:
        guard_reasons.append(
            f"only {primary_n_boxes} field(s) located by OCR "
            f"(need at least 3)")
    if ocr_attempted and not amount_found_primary:
        guard_reasons.append("no amount found by OCR")
    layout_guard = {
        "triggered": bool(guard_reasons),
        "reason": "; ".join(guard_reasons),
        "fields_found_primary": primary_n_boxes,
        "amount_found": bool(amount_found_primary),
        "fields_found_total": len(field_boxes),
    }
    if layout_guard["triggered"]:
        verdict = "Uncertain — manual check"
        fused_score = 0.5
        named_type, naming_method = "unknown", "guard:insufficient-evidence"
    elif verdict == "Likely Genuine":
        # Naming only answers "which tamper?" for receipts the fusion
        # does NOT call genuine. A "Likely Genuine" verdict with a
        # tamper name attached was a v2 wart (the naming fallback could
        # return a type for a genuine receipt).
        named_type, naming_method = "genuine", "none:likely-genuine"
    else:
        named_type, naming_method = name_tamper_v3(
            fields or {}, word_boxes, suspect, field_max, cons_suspect,
            fused_score=fused_score, n_fields_found=len(field_boxes))

    return {
        "field_scores": {k: round(v, 3) for k, v in field_scores.items()},
        "suspect_field": suspect,
        "field_max_score": round(field_max, 3),
        "field_top2mean": round(field_top2mean, 3),
        "consistency_rf_score": round(cons_rf_score, 3),
        "consistency_un_score": round(float(cons_un), 3),
        "consistency_suspect_field": cons_suspect,
        "consistency_disabled": bool(consistency_disabled),
        "tamper_type": named_type,
        "tamper_naming_method": naming_method,
        "forensic": feats,
        "rule_checks": [{"name": n, "passed": ok, "detail": d}
                        for n, ok, d in checks],
        "rule_violations": violations,
        "ocr_status": ocr_status
        or ("OCR skipped — field scores unavailable"
            if not use_ocr else "OCR read no fields from the image"),
        "ocr_fields": fields or {},
        "ocr_dark_mode": bool(ocr_info.get("dark", False)),
        "ocr_second_chance_amount": ocr_info.get("second_chance_amount"),
        "field_boxes": {k: [int(x) for x in v]
                        for k, v in field_boxes.items()},
        "fused_score": round(fused_score, 3),
        "fused_score_raw": round(fused_score_raw, 3),
        "verdict": verdict,
        "layout_guard": layout_guard,
    }


def predict_path(path, fields=None, use_ocr=True):
    return predict_image(load_image(path), fields=fields, use_ocr=use_ocr)


if __name__ == "__main__":
    import json
    path = sys.argv[1]
    print(json.dumps(predict_path(path), indent=2, default=str))
