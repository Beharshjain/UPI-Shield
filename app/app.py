"""UPI Shield — Streamlit demo app (v3).

Single upload: verdict (Likely Genuine / Uncertain / Likely
Tampered), fused score vs field-max and consistency scores,
suspect-field highlight (the field the classifier flagged),
ELA heatmap and noise-residual view, per-field scores, OCR table
and rule checks. Batch upload: a results table for many
screenshots with a downloadable CSV report.

The v3 model is field-local: it scores each field separately and
compares fields against each other in the same receipt, instead
of classifying whole-image pixels (see README "What changed in
v3"). There is no Grad-CAM view any more — the suspect-field
highlight is the v3 replacement: it shows exactly which field
was flagged, rather than a whole-image heatmap.

Run from the repo root:
    streamlit run app/app.py
"""
import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FUSION_HIGH, FUSION_LOW  # noqa: E402
from src.features_ela import ela_image  # noqa: E402
from src.ocr import OCR_AVAILABLE  # noqa: E402
from src.predict import (  # noqa: E402
    get_field_model, get_fusion, highlight_suspect_field, predict_image)

st.set_page_config(page_title="UPI Shield — Fake Receipt Detector",
                   layout="wide")
st.title("UPI Shield — Fake UPI Receipt Detector")

st.warning(
    "Synthetic-data proof of concept. This model was trained only on "
    "computer-generated receipts in generic layouts — never on real "
    "payment screenshots. It is a demo of forgery-detection methods, "
    "not a forensic tool. Never accuse a real person of fraud on the "
    "basis of this app alone; a bank must verify any real transaction.")

@st.cache_resource
def load_all():
    return get_field_model(), get_fusion()


field_model, fusion = load_all()
st.caption(f"OCR (Tesseract): {'available' if OCR_AVAILABLE else 'not installed — type the values you see'}"
           f"  •  Model (v3): per-field classifier + within-image "
           f"consistency + forensic stats + rule checks, fused by a "
           f"random forest. Unseen-layout accuracy 0.81 (D) / 0.77 (E).")


def noise_residual_view(img):
    import numpy as np
    from PIL import ImageFilter
    grey = np.asarray(img.convert("L"), dtype=np.float32)
    blurred = np.asarray(img.convert("L").filter(
        ImageFilter.GaussianBlur(radius=2)), dtype=np.float32)
    resid = np.clip(np.abs(grey - blurred) * 6, 0, 255).astype("uint8")
    return Image.fromarray(resid)


def render_single(img, fields=None):
    result = predict_image(img, fields=fields)
    verdict = result["verdict"]
    guard = result.get("layout_guard") or {}
    if guard.get("triggered"):
        # v3.1 layout guard: the pipeline did not recognise this
        # receipt's layout, so the verdict below is deliberately
        # Uncertain — the raw fused score is shown for transparency
        # but must not be read as a decision.
        st.error(
            "### Warning: Layout not recognised — cannot decide\n\n"
            f"{guard.get('reason', '')}. "
            f"Only {guard.get('fields_found_primary', 0)} field(s) were "
            "located by OCR on the primary pass, so this receipt does "
            "not look like the synthetic layouts the model was trained "
            "on (for example a real dark-mode app screenshot). "
            "The model cannot decide on this image: **manual check "
            "needed — do not treat this as evidence the receipt is "
            "fake.** "
            f"(Raw fused score was {result.get('fused_score_raw', '—'):.2f}; "
            "it is ignored when the guard fires.)")
    if verdict.startswith("Likely Tampered"):
        st.error(f"### {verdict}  — fused score {result['fused_score']:.2f}")
    elif verdict.startswith("Likely Genuine"):
        st.success(f"### {verdict}  — fused score {result['fused_score']:.2f}")
    else:
        st.warning(f"### {verdict}  — fused score {result['fused_score']:.2f}")
    st.write(f"Field-max P(tampered): **{result['field_max_score']:.2f}**  •  "
             f"Consistency P(tampered): **{result['consistency_rf_score']:.2f}**  •  "
             f"Fused P(tampered): **{result['fused_score']:.2f}**  •  "
             f"Suspect field: **{result['suspect_field'] or '—'}**  •  "
             f"Predicted tamper type: **{result['tamper_type']}** "
             f"(named by {result.get('tamper_naming_method', '—')})")
    if result.get("consistency_disabled"):
        st.caption("Consistency check disabled — too few fields were "
                   "located to compare fields against each other, so "
                   "its score is 0 and cannot drive the verdict.")
    if result.get("ocr_dark_mode"):
        st.caption("Dark-mode image detected. The amount was looked for "
                   "with an extra sparse-text OCR pass; if it was found "
                   "that way it is shown in the OCR table below.")
    st.write("Verdict bands: "
             f"< {FUSION_LOW:.2f} Likely Genuine, "
             f"{FUSION_LOW:.2f}–{FUSION_HIGH:.2f} Uncertain, "
             f"> {FUSION_HIGH:.2f} Likely Tampered.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Receipt")
        st.image(img, width="stretch")
    with col2:
        st.subheader("Suspect field (v3 — replaces Grad-CAM)")
        st.image(highlight_suspect_field(
            img, {k: tuple(v) for k, v in result["field_boxes"].items()},
            result["suspect_field"]), width="stretch")
        st.caption("The red box is the field the classifier scored "
                   "highest. A tampered field should differ from the "
                   "other fields in the same receipt; if no field is "
                   "boxed, no single field stood out.")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("ELA heatmap")
        st.image(ela_image(img), width="stretch")
        st.caption("Error Level Analysis: bright areas compressed "
                   "differently from the rest — edited regions light up.")
    with col4:
        st.subheader("Noise residual")
        st.image(noise_residual_view(img), width="stretch")
        st.caption("Image minus a blurred copy. Pasted text usually has "
                   "a different noise pattern from the background.")

    st.subheader("Per-field tamper scores")
    st.table(pd.DataFrame(
        [{"field": k, "P(tampered)": v}
         for k, v in result["field_scores"].items()]))
    st.caption("Each field is scored on its own crop, so the layout "
               "cannot leak into the score. A genuine receipt's fields "
               "all score low; a tampered receipt has one high field.")

    st.subheader("OCR — what the app could read")
    st.caption(result["ocr_status"] or "OCR ran.")
    if result["ocr_fields"]:
        st.table(pd.DataFrame(
            [{"field": k, "read as": v}
             for k, v in result["ocr_fields"].items()]))
    else:
        st.write("No fields read by OCR.")

    st.subheader("Rule checks (text consistency)")
    for c in result["rule_checks"]:
        icon = "PASS" if c["passed"] is True else \
            "FAIL" if c["passed"] is False else "—"
        st.write(f"{icon} **{c['name']}** — {c['detail']}")
    st.caption("The amount-vs-words check is the one the pixels cannot "
               "do: a forger usually changes the digits but forgets the "
               "words line underneath.")
    return result


tab_single, tab_batch = st.tabs(["Single receipt", "Batch (many receipts)"])

with tab_single:
    up = st.file_uploader("Upload a UPI receipt screenshot (PNG/JPG)",
                          type=["png", "jpg", "jpeg"], key="single")
    if not OCR_AVAILABLE:
        with st.expander("OCR is not installed — type what you see (optional)"):
            m_amount = st.text_input("Amount as shown (e.g. ₹1,234.00)")
            m_words = st.text_input("Amount in words line")
            m_utr = st.text_input("UTR / Transaction ID")
            m_date = st.text_input("Date (e.g. 12 Nov 2025)")
            m_time = st.text_input("Time (e.g. 14:32)")
            manual = {"amount": m_amount or None, "words": m_words or None,
                      "utr": m_utr or None, "date": m_date or None,
                      "time": m_time or None}
            manual = {k: v for k, v in manual.items() if v}
    else:
        manual = None
    if up is not None:
        img = Image.open(io.BytesIO(up.read())).convert("RGB")
        render_single(img, fields=manual if manual else None)

with tab_batch:
    ups = st.file_uploader("Upload several receipts (PNG/JPG)",
                           type=["png", "jpg", "jpeg"],
                           accept_multiple_files=True, key="batch")
    if ups:
        rows = []
        prog = st.progress(0)
        for i, f in enumerate(ups):
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
            r = predict_image(img)
            rows.append({
                "file": f.name, "verdict": r["verdict"],
                "fused_score": round(r["fused_score"], 3),
                "field_max_score": round(r["field_max_score"], 3),
                "consistency_score": round(r["consistency_rf_score"], 3),
                "suspect_field": r["suspect_field"],
                "tamper_type": r["tamper_type"],
                "rule_violations": r["rule_violations"],
                "layout_guard": bool((r.get("layout_guard") or {})
                                     .get("triggered")),
            })
            prog.progress((i + 1) / len(ups))
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch")
        st.download_button("Download CSV report",
                           df.to_csv(index=False).encode(),
                           file_name="upi_shield_batch_report.csv",
                           mime="text/csv")
        st.caption("Batch mode runs the full v3 pipeline (OCR + fields + "
                   "consistency) per receipt; open a single receipt to "
                   "see the field highlight and ELA views.")
