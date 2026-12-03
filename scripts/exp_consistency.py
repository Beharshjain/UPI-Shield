"""Experiment A (v3) — within-image consistency, no CNN.

Two scorers, both layout-invariant by construction (they only ever
see deviations from the receipt's own median field):
  * unsupervised: per-field mean |z| of deviations, standardised by
    TRAIN-genuine scales; receipt score = max field score.
  * RF: random forest over the consistency vector, trained on train
    (A/B/C) only.

Thresholds are picked on TRAIN (max Youden J) — never on test/D/E.
Evaluated on val, test, gen_test (D) and gen_test_e (E, clean).
Also reports field-naming accuracy (suspect field == true field)
for non-recompressed tampers (recompressed has no single field).

Run from the repo root:  python -m scripts.exp_consistency
Writes results/v3_consistency.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MANIFEST, RESULTS_DIR  # noqa: E402
from src.field_features import (  # noqa: E402
    BASE_FEATURES, FIELDS, TAMPER_TO_FIELD, consistency_vector,
    unsupervised_outlier)

MANIFEST_E = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"
CACHE_PATH = RESULTS_DIR / "v3_cache.json"


def _median(vals):
    return float(np.median(vals)) if vals else 0.0


def build_scales(df, cache):
    """Per (field, feature) mean/std of deviation-from-median on
    TRAIN genuine receipts only."""
    devs = {}
    for _, row in df[df["label"] == "genuine"].iterrows():
        pf = cache[row["filename"]]["per_field"]
        present = [f for f in FIELDS if f in pf]
        for f in FIELDS:
            if f not in pf:
                continue
            for feat in BASE_FEATURES:
                med = _median([pf[g][feat] for g in present])
                devs.setdefault((f, feat), []).append(pf[f][feat] - med)
    return {k: (float(np.mean(v)), float(np.std(v) or 1.0))
            for k, v in devs.items()}


def _youden_threshold(y, s):
    ths = np.quantile(s, np.linspace(0.05, 0.95, 91))
    best_t, best_j = 0.5, -1
    for t in ths:
        pred = (s >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum()
        j = tp / max(1, y.sum()) + tn / max(1, (1 - y).sum()) - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def _report(df, y, s_un, s_rf, field_pred, t_un, t_rf):
    def acc(s, t):
        return float(((s >= t).astype(int) == y).mean())
    out = {
        "n": int(len(df)),
        "unsupervised": {
            "auc": round(float(roc_auc_score(y, s_un)), 3),
            "accuracy@train_threshold": round(acc(s_un, t_un), 3),
            "threshold": round(t_un, 3),
            "genuine_accuracy": round(float(
                (s_un[y == 0] < t_un).mean()), 3),
            "tampered_detection": round(float(
                (s_un[y == 1] >= t_un).mean()), 3),
        },
        "rf": {
            "auc": round(float(roc_auc_score(y, s_rf)), 3),
            "accuracy@train_threshold": round(acc(s_rf, t_rf), 3),
            "threshold": round(t_rf, 3),
            "genuine_accuracy": round(float(
                (s_rf[y == 0] < t_rf).mean()), 3),
            "tampered_detection": round(float(
                (s_rf[y == 1] >= t_rf).mean()), 3),
        },
        "per_difficulty": [],
        "per_tamper": [],
        "field_naming": {},
    }
    for d in ["easy", "subtle", "hard"]:
        m = df["difficulty"].values == d
        if m.sum():
            out["per_difficulty"].append({
                "difficulty": d, "n": int(m.sum()),
                "unsupervised": round(float((s_un[m] >= t_un).mean()), 3),
                "rf": round(float((s_rf[m] >= t_rf).mean()), 3)})
    m = df["label"].values == "genuine"
    out["per_difficulty"].append({
        "difficulty": "none (genuine)", "n": int(m.sum()),
        "unsupervised": round(float((s_un[m] < t_un).mean()), 3),
        "rf": round(float((s_rf[m] < t_rf).mean()), 3)})
    for t in sorted(df[df["label"] == "tampered"]["tamper_type"].unique()):
        m = df["tamper_type"].values == t
        out["per_tamper"].append({
            "tamper_type": t, "n": int(m.sum()),
            "unsupervised_detection": round(float((s_un[m] >= t_un).mean()), 3),
            "rf_detection": round(float((s_rf[m] >= t_rf).mean()), 3)})
    # Field naming (unsupervised argmax field) on non-recompressed tampers.
    named, total = 0, 0
    per_type = {}
    for i, (_, row) in enumerate(df.iterrows()):
        if row["label"] != "tampered" or row["tamper_type"] == "recompressed":
            continue
        total += 1
        want = TAMPER_TO_FIELD[row["tamper_type"]]
        ok = field_pred[i] == want
        named += int(ok)
        per_type.setdefault(row["tamper_type"], [0, 0])
        per_type[row["tamper_type"]][0] += int(ok)
        per_type[row["tamper_type"]][1] += 1
    out["field_naming"] = {
        "overall": round(named / max(1, total), 3), "n": total,
        "per_type": {k: round(v[0] / v[1], 3) for k, v in per_type.items()},
    }
    # Field coverage: how often OCR located each field.
    return out


def main():
    cache = json.loads(CACHE_PATH.read_text())
    df = pd.read_csv(MANIFEST, dtype={"utr": str, "shown_utr": str})
    df_e = pd.read_csv(MANIFEST_E, dtype={"utr": str, "shown_utr": str})
    df = pd.concat([df, df_e], ignore_index=True)
    df["binary"] = (df["label"] == "tampered").astype(int)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    scales = build_scales(train_df, cache)

    def feats(sub):
        vecs, s_un, fields_pred = [], [], []
        for _, row in sub.iterrows():
            pf = cache[row["filename"]]["per_field"]
            vec, _ = consistency_vector(pf)
            vecs.append(vec)
            s, fs = unsupervised_outlier(pf, scales)
            s_un.append(s)
            fields_pred.append(max(fs, key=fs.get))
        return np.stack(vecs), np.array(s_un), fields_pred

    X_train, s_un_train, _ = feats(train_df)
    y_train = train_df["binary"].values
    rf = RandomForestClassifier(n_estimators=300, random_state=42,
                                class_weight="balanced_subsample", n_jobs=2)
    rf.fit(X_train, y_train)
    t_un = _youden_threshold(y_train, s_un_train)
    t_rf = _youden_threshold(y_train, rf.predict_proba(X_train)[:, 1])

    results = {"thresholds_from_train": {
        "unsupervised": t_un, "rf": t_rf}}
    for tag in ["val", "test", "gen_test", "gen_test_e"]:
        sub = df[df["split"] == tag].reset_index(drop=True)
        X, s_un, fp = feats(sub)
        s_rf = rf.predict_proba(X)[:, 1]
        results[tag] = _report(sub, sub["binary"].values, s_un, s_rf,
                               fp, t_un, t_rf)
        r = results[tag]
        print(f"{tag}: unsupervised acc={r['unsupervised']['accuracy@train_threshold']:.3f} "
              f"(genuine {r['unsupervised']['genuine_accuracy']:.3f}) "
              f"rf acc={r['rf']['accuracy@train_threshold']:.3f} "
              f"(genuine {r['rf']['genuine_accuracy']:.3f}) "
              f"field naming={r['field_naming']['overall']:.3f}")
    # Field coverage across all images.
    cov = {f: float(np.mean([f in cache[fn]["field_boxes"]
                             for fn in df["filename"]])) for f in FIELDS}
    results["field_coverage_ocr"] = {k: round(v, 3) for k, v in cov.items()}
    print("field coverage (OCR located):", results["field_coverage_ocr"])
    (RESULTS_DIR / "v3_consistency.json").write_text(
        json.dumps(results, indent=2))
    print("wrote results/v3_consistency.json")


if __name__ == "__main__":
    main()
