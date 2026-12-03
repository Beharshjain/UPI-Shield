"""v2 baseline on the fresh unseen layout E (and D, for reference).

Loads the shipped v2 models (ELA winner + RGB variant) and scores
them on template E, which v2 never saw and which was never used to
tune v2. No OCR naming pass here — binary + verdict numbers only
(naming on E is done in the v3 evaluation, reusing the OCR cache).

Run from the repo root:  python -m scripts.v2_on_e
Writes results/v2_on_e.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    FUSION_ELA_PATH, FUSION_RGB_PATH, MANIFEST, MODEL_ELA_PATH,
    MODEL_RGB_PATH, RAW_DIR, RESULTS_DIR)
from src.evaluate import binary_metrics, calibration, verdict_breakdown  # noqa: E402
from src.forensics import FORENSIC_FEATURES, forensic_features  # noqa: E402
from src.model import load_image  # noqa: E402
from src.rules import run_rule_checks  # noqa: E402
from src.train import fields_from_row, fusion_features, load_manifest  # noqa: E402

MANIFEST_E = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"


def _x_for(df):
    rows = []
    for _, row in df.iterrows():
        img = load_image(RAW_DIR / row["filename"])
        feats = forensic_features(img)
        _, violations = run_rule_checks(fields_from_row(row))
        checks, _ = run_rule_checks(fields_from_row(row))
        checked = sum(1 for _, ok, _ in checks if ok is not None)
        rows.append([feats[k] for k in FORENSIC_FEATURES] +
                    [float(violations), float(checked)])
    return np.array(rows, dtype=np.float32)


def _score(model, fusion, df, variant):
    from src.evaluate import cnn_predict
    binary, tamper, _ = cnn_predict(model, df, variant)
    X = fusion_features(binary, tamper, _x_for(df))
    fused_p = fusion.predict_proba(X)[:, 1]
    y = df["binary"].values
    m = {}
    m.update(binary_metrics(y, binary[:, 1], "cnn"))
    m.update(binary_metrics(y, fused_p, "fused"))
    m["n"] = int(len(df))
    m["n_tampered"] = int(y.sum())
    m.update(verdict_breakdown(y, fused_p))
    ece, bins = calibration(y, fused_p)
    m["fused_ece"] = ece
    m["calibration_bins"] = bins
    gen = df[df["label"] == "genuine"]
    tam = df[df["label"] == "tampered"]
    gp = np.where(df["label"].values == "genuine")[0]
    tp = np.where(df["label"].values == "tampered")[0]
    m["genuine_accuracy_fused"] = float(
        ((fused_p[gp] < 0.5).mean())) if len(gp) else None
    m["genuine_accuracy_cnn"] = float(
        ((binary[gp, 1] < 0.5).mean())) if len(gp) else None
    m["tampered_detection_fused"] = float(
        ((fused_p[tp] >= 0.5).mean())) if len(tp) else None
    m["per_difficulty"] = []
    for d in ["easy", "subtle", "hard"]:
        sub = df[df["difficulty"] == d]
        pos = [df.index.get_loc(i) for i in sub.index]
        m["per_difficulty"].append({
            "difficulty": d, "n": int(len(sub)),
            "fused_accuracy": round(float(
                ((fused_p[pos] >= 0.5).astype(int) == y[pos]).mean()), 3),
            "cnn_accuracy": round(float(
                ((binary[pos, 1] >= 0.5).astype(int) == y[pos]).mean()), 3)})
    m["per_difficulty"].append({
        "difficulty": "none (genuine)", "n": int(len(gen)),
        "fused_accuracy": round(float(m["genuine_accuracy_fused"]), 3),
        "cnn_accuracy": round(float(m["genuine_accuracy_cnn"]), 3)})
    m["per_tamper"] = []
    for t in sorted(df[df["label"] == "tampered"]["tamper_type"].unique()):
        sub = df[df["tamper_type"] == t]
        pos = [df.index.get_loc(i) for i in sub.index]
        m["per_tamper"].append({
            "tamper_type": t, "n": int(len(sub)),
            "fused_detection_rate": round(
                float((fused_p[pos] >= 0.5).mean()), 3),
            "cnn_detection_rate": round(
                float((binary[pos, 1] >= 0.5).mean()), 3)})
    return m


def main():
    from src.config import DIFFICULTIES, MULTI_CLASSES
    df_e = pd.read_csv(MANIFEST_E, dtype={"utr": str, "shown_utr": str})
    df_e["binary"] = (df_e["label"] == "tampered").astype(int)
    df_e["tamper_idx"] = df_e["tamper_type"].map(
        {c: i for i, c in enumerate(MULTI_CLASSES)}).fillna(0).astype(int)
    df_e["diff_idx"] = df_e["difficulty"].map(
        {c: i for i, c in enumerate(DIFFICULTIES)}).fillna(0).astype(int)
    df_e = df_e.reset_index(drop=True)
    out = {}
    for variant, mpath, fpath in [
            ("ela", MODEL_ELA_PATH, FUSION_ELA_PATH),
            ("rgb", MODEL_RGB_PATH, FUSION_RGB_PATH)]:
        model = tf.keras.models.load_model(mpath)
        fusion = joblib.load(fpath)
        out[variant] = _score(model, fusion, df_e, variant)
        print(f"v2 {variant} on E: fused={out[variant]['fused_accuracy']:.3f} "
              f"cnn={out[variant]['cnn_accuracy']:.3f} "
              f"genuine_fused={out[variant]['genuine_accuracy_fused']:.3f}")
    (RESULTS_DIR / "v2_on_e.json").write_text(json.dumps(out, indent=2))
    print("wrote results/v2_on_e.json")


if __name__ == "__main__":
    main()
