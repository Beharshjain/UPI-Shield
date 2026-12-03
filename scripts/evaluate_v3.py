"""Full v3 evaluation: field CNN + consistency + fusion.

Base scores per receipt (all from OCR boxes — the inference path):
  * field_max / field_top2mean: max / mean-of-top-2 field-crop CNN
    scores; suspect field = argmax (also the v3 tamper naming).
  * cons_un: unsupervised within-image outlier score (max field
    mean |z| vs train-genuine scales).
  * cons_rf: random-forest probability over the consistency vector.
  * global forensic stats + rule violations (for `recompressed`,
    which has no single tampered field).

Honesty rules for this script:
  * Fusion (random forest) is trained on OUT-OF-FOLD train scores
    only — never on test, D or E, and never on the final models'
    own train scores. Thresholds (0.35/0.65) are validated on val,
    which the fusion never saw.
  * D is reported but is no longer uncontaminated (v2 was tuned
    against it). E is the clean held-out test.
  * Naming: rules first, then the suspect field, then the
    consistency argmax — never "genuine" (v2 wart fix).

Run from the repo root:  python -m scripts.evaluate_v3
Writes results/metrics_v3.json, results/fusion_v3.joblib
"""
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    FUSION_HIGH, FUSION_LOW, MANIFEST, RAW_DIR, RESULTS_DIR)
from src.field_features import (  # noqa: E402
    BASE_FEATURES, FIELDS, FIELD_TO_TAMPER, TAMPER_TO_FIELD,
    consistency_vector, field_base_features, field_crop_array,
    unsupervised_outlier)
from src.forensics import FORENSIC_FEATURES, forensic_features  # noqa: E402
from src.naming import _confident, _field_confidences  # noqa: E402
from src.rules import run_rule_checks  # noqa: E402

MANIFEST_E = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"
CACHE_PATH = RESULTS_DIR / "v3_cache.json"
SCORES_PATH = RESULTS_DIR / "v3_field_scores.npz"
# The field model is the descriptor random forest
# (scripts/train_field_model.py). A Keras field CNN was tried first
# and stopped: it could not finish one fold on this CPU.
FIELD_MODEL_PATH = RESULTS_DIR / "field_model_v3.joblib"
FUSION_V3_PATH = RESULTS_DIR / "fusion_v3.joblib"


def _median(vals):
    return float(np.median(vals)) if vals else 0.0


def build_scales(df, cache):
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


def receipt_field_scores(scores, split, filenames):
    """Group per-field CNN scores by receipt -> max/top2/suspect."""
    if split == "train":
        preds = scores["oof_train"]
        idx = [tuple(x) for x in scores["idx_train"]]
    else:
        preds = scores[f"pred_{split}"]
        idx = [tuple(x) for x in scores[f"idx_{split}"]]
    by_file = {}
    for (fn, f), p in zip(idx, preds):
        by_file.setdefault(fn, {})[f] = float(p)
    out = {}
    for fn in filenames:
        d = by_file.get(fn, {})
        if not d:
            out[fn] = {"max": 0.0, "top2mean": 0.0, "suspect": None,
                       "scores": {}}
            continue
        srt = sorted(d.values(), reverse=True)
        top2 = srt[:2]
        out[fn] = {"max": float(srt[0]),
                   "top2mean": float(np.mean(top2)),
                   "suspect": max(d, key=d.get), "scores": d}
    return out


def name_v3(cache_entry, field_suspect, field_max, cons_suspect,
            fused_score=None):
    """Thin wrapper over src/naming.py:name_tamper_v3 (the single
    implementation, shared with src/predict.py)."""
    from src.naming import name_tamper_v3
    return name_tamper_v3(
        cache_entry["fields"], cache_entry["word_boxes"], field_suspect,
        field_max, cons_suspect, fused_score=fused_score,
        n_fields_found=len(cache_entry.get("field_boxes", {})))


def verdict_from_score(score):
    if score < FUSION_LOW:
        return "Likely Genuine"
    if score > FUSION_HIGH:
        return "Likely Tampered"
    return "Uncertain — manual check"


def binary_metrics(y, p, name):
    pred = (p >= 0.5).astype(int)
    return {
        f"{name}_accuracy": float(accuracy_score(y, pred)),
        f"{name}_precision": float(precision_score(y, pred, zero_division=0)),
        f"{name}_recall": float(recall_score(y, pred, zero_division=0)),
        f"{name}_f1": float(f1_score(y, pred, zero_division=0)),
        f"{name}_roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
    }


def calibration(y, p, n_bins=5):
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        m = (p >= bins[b]) & (p < bins[b + 1] if b < n_bins - 1 else p <= 1)
        if m.sum() == 0:
            continue
        conf = float(p[m].mean())
        acc = float(y[m].mean())
        ece += abs(conf - acc) * m.sum() / len(y)
        rows.append({"bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}",
                     "n": int(m.sum()), "mean_score": round(conf, 3),
                     "frac_tampered": round(acc, 3)})
    return float(ece), rows


def evaluate_split(df, fused_p, field_max, cons_rf_p, cons_un, named):
    y = df["binary"].values
    m = {}
    m.update(binary_metrics(y, fused_p, "fused"))
    m.update(binary_metrics(y, field_max, "field_max"))
    m.update(binary_metrics(y, cons_rf_p, "cons_rf"))
    m.update(binary_metrics(y, cons_un, "cons_un"))
    m["n"] = int(len(df))
    m["n_tampered"] = int(y.sum())
    verdicts = [verdict_from_score(s) for s in fused_p]
    for v in ["Likely Genuine", "Likely Tampered",
              "Uncertain — manual check"]:
        m[f"verdict_{v}"] = int(sum(1 for x in verdicts if x == v))
    decided = [(yy, vv) for yy, vv in zip(y, verdicts)
               if vv != "Uncertain — manual check"]
    if decided:
        m["verdict_decided_accuracy"] = float(sum(
            1 for yy, vv in decided
            if (yy == 1) == (vv == "Likely Tampered")) / len(decided))
        m["verdict_decided_n"] = len(decided)
    ece, bins = calibration(y, fused_p)
    m["fused_ece"] = ece
    m["calibration_bins"] = bins
    gen = y == 0
    m["genuine_accuracy_fused"] = round(float((fused_p[gen] < 0.5).mean()), 3)
    m["genuine_accuracy_field_max"] = round(
        float((field_max[gen] < 0.5).mean()), 3)
    m["tampered_detection_fused"] = round(
        float((fused_p[~gen] >= 0.5).mean()), 3)
    # Per difficulty / tamper + naming.
    m["per_difficulty"] = []
    for d in ["easy", "subtle", "hard"]:
        pos = np.where(df["difficulty"].values == d)[0]
        if len(pos):
            m["per_difficulty"].append({
                "difficulty": d, "n": int(len(pos)),
                "fused_accuracy": round(float(
                    ((fused_p[pos] >= 0.5).astype(int) == y[pos]).mean()), 3),
                "field_max_accuracy": round(float(
                    ((field_max[pos] >= 0.5).astype(int) == y[pos]).mean()), 3),
                "cons_rf_accuracy": round(float(
                    ((cons_rf_p[pos] >= 0.5).astype(int) == y[pos]).mean()), 3)})
    pos = np.where(gen)[0]
    m["per_difficulty"].append({
        "difficulty": "none (genuine)", "n": int(len(pos)),
        "fused_accuracy": m["genuine_accuracy_fused"],
        "field_max_accuracy": m["genuine_accuracy_field_max"],
        "cons_rf_accuracy": round(float(
            (cons_rf_p[pos] < 0.5).mean()), 3)})
    m["per_tamper"] = []
    naming_rows = []
    for t in sorted(df[df["label"] == "tampered"]["tamper_type"].unique()):
        pos = np.where(df["tamper_type"].values == t)[0]
        exact = float(np.mean(
            [named[i] == t for i in pos])) if len(pos) else 0.0
        naming_rows.append({"tamper_type": t, "n": int(len(pos)),
                            "named_exact_accuracy": round(exact, 3)})
        m["per_tamper"].append({
            "tamper_type": t, "n": int(len(pos)),
            "fused_detection_rate": round(
                float((fused_p[pos] >= 0.5).mean()), 3),
            "field_max_detection_rate": round(
                float((field_max[pos] >= 0.5).mean()), 3),
            "exact_type_accuracy": round(exact, 3)})
    tam_idx = np.where(y == 1)[0]
    m["naming"] = {
        "overall_named_exact_accuracy": round(float(np.mean(
            [named[i] == df.iloc[i]["tamper_type"] for i in tam_idx])), 3),
        "per_type": naming_rows,
    }
    m["tamper_type_exact_accuracy"] = \
        m["naming"]["overall_named_exact_accuracy"]
    return m


def main():
    t0 = time.time()
    cache = json.loads(CACHE_PATH.read_text())
    scores = np.load(SCORES_PATH, allow_pickle=True)
    df = pd.read_csv(MANIFEST, dtype={"utr": str, "shown_utr": str})
    df_e = pd.read_csv(MANIFEST_E, dtype={"utr": str, "shown_utr": str})
    df = pd.concat([df, df_e], ignore_index=True)
    df["binary"] = (df["label"] == "tampered").astype(int)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    scales = build_scales(train_df, cache)

    # ---- consistency vectors + unsupervised scores, all splits ----
    def cons_for(sub):
        vecs, un, suspects = [], [], []
        for _, row in sub.iterrows():
            pf = cache[row["filename"]]["per_field"]
            vec, _ = consistency_vector(pf)
            vecs.append(vec)
            s, fs = unsupervised_outlier(pf, scales)
            un.append(s)
            suspects.append(max(fs, key=fs.get))
        return np.stack(vecs), np.array(un), suspects

    Xc_train, un_train, _ = cons_for(train_df)
    y_train = train_df["binary"].values
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rf_oof = cross_val_predict(
        RandomForestClassifier(n_estimators=300, random_state=42,
                               class_weight="balanced_subsample", n_jobs=2),
        Xc_train, y_train, cv=skf, method="predict_proba")[:, 1]
    cons_rf = RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced_subsample", n_jobs=2)
    cons_rf.fit(Xc_train, y_train)
    joblib.dump({"rf": cons_rf, "scales": scales},
                RESULTS_DIR / "v3_consistency.joblib")

    def fusion_row(fn, fmax, top2, un_s, rf_p):
        ce = cache[fn]
        return [fmax, top2, un_s, rf_p] + \
            [ce["forensic"][k] for k in FORENSIC_FEATURES] + \
            [float(ce["rule_violations"]), float(ce["rule_checked"])]

    # ---- assemble per-split score tables ----
    splits = {}
    for tag in ["train", "val", "test", "gen_test", "gen_test_e"]:
        sub = df[df["split"] == tag].reset_index(drop=True)
        fs = receipt_field_scores(scores, tag, list(sub["filename"]))
        Xc, un, suspects = cons_for(sub)
        rf_p = cons_rf.predict_proba(Xc)[:, 1] if tag != "train" else rf_oof
        fmax = np.array([fs[fn]["max"] for fn in sub["filename"]])
        top2 = np.array([fs[fn]["top2mean"] for fn in sub["filename"]])
        Xf = np.array([fusion_row(fn, fs[fn]["max"], fs[fn]["top2mean"],
                                  u, r)
                       for fn, u, r in zip(sub["filename"], un, rf_p)],
                      dtype=np.float32)
        splits[tag] = {"df": sub, "field": fs, "Xc": Xc, "un": un,
                       "suspects": suspects, "rf_p": rf_p,
                       "fmax": fmax, "top2": top2, "Xf": Xf}

    # ---- fusion trained on OOF-train only; thresholds validated on val ----
    fusion = RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced_subsample", n_jobs=2)
    fusion.fit(splits["train"]["Xf"], y_train)
    joblib.dump(fusion, FUSION_V3_PATH)
    print("fusion features:",
          sorted(zip(["field_max", "field_top2mean", "cons_un", "cons_rf"] +
                     FORENSIC_FEATURES + ["rule_violations", "rule_checked"],
                     fusion.feature_importances_),
                 key=lambda kv: -kv[1])[:6], flush=True)

    metrics = {"approach": "v3 field-local + within-image consistency",
               "fusion_trained_on": "OOF train only (field CNN 2-fold OOF, "
               "consistency RF 3-fold OOF); thresholds validated on val"}
    for tag in ["val", "test", "gen_test", "gen_test_e"]:
        s = splits[tag]
        fused_p = fusion.predict_proba(s["Xf"])[:, 1]
        # Naming (rules -> suspect field -> consistency argmax).
        named = []
        for i, (_, row) in enumerate(s["df"].iterrows()):
            if row["label"] == "genuine":
                named.append((None, None))
                continue
            fn = row["filename"]
            name, method = name_v3(
                cache[fn], s["field"][fn]["suspect"],
                s["field"][fn]["max"], s["suspects"][i],
                fused_score=float(fused_p[i]))
            named.append((name, method))
        named_types = [n[0] if n[0] else "genuine" for n in named]
        m = evaluate_split(s["df"], fused_p, s["fmax"], s["rf_p"], s["un"],
                           named_types)
        # Naming method counts need the real methods, not the type list.
        m["naming"]["method_counts"] = dict(Counter(
            [n[1] for n in named if n[1]]))
        metrics[tag] = m
        print(f"{tag}: fused={m['fused_accuracy']:.3f} "
              f"field_max={m['field_max_accuracy']:.3f} "
              f"cons_rf={m['cons_rf_accuracy']:.3f} "
              f"genuine_fused={m['genuine_accuracy_fused']:.3f} "
              f"naming={m['tamper_type_exact_accuracy']:.3f}", flush=True)

    # ---- robustness on test (field descriptors + consistency
    # recomputed on transformed images; cached OCR boxes reused —
    # JPEG keeps geometry, the 95% crop shifts boxes by <5%) ----
    field_model = joblib.load(FIELD_MODEL_PATH)
    from src.field_features import crop_descriptors
    test = splits["test"]
    test_df = test["df"]
    y_test = test_df["binary"].values

    def score_transformed(transform):
        """Batched field-descriptor scoring per condition."""
        from src.features_ela import ela_image as _ela
        from PIL import Image
        per_img = []
        all_desc, owners = [], []
        for ii, (_, row) in enumerate(test_df.iterrows()):
            img = Image.open(RAW_DIR / row["filename"]).convert("RGB")
            img = transform(img)
            ce = cache[row["filename"]]
            boxes = {k: tuple(v) for k, v in ce["field_boxes"].items()}
            ela = np.asarray(_ela(img), dtype=np.float32).mean(axis=2)
            pf, _ = field_base_features(img, boxes=boxes)
            vec, _ = consistency_vector(pf)
            s_un, fs = unsupervised_outlier(pf, scales)
            rf_p = float(cons_rf.predict_proba([vec])[0][1])
            feats = forensic_features(img)
            start = len(all_desc)
            for f in FIELDS:
                if f not in boxes:
                    continue
                arr = field_crop_array(img, ela, boxes[f])
                desc = crop_descriptors((arr * 255).astype(np.uint8))
                onehot = np.zeros(len(FIELDS), dtype=np.float32)
                onehot[FIELDS.index(f)] = 1.0
                all_desc.append(np.concatenate([desc, onehot]))
                owners.append(ii)
            per_img.append({"rf_p": rf_p, "un": s_un, "feats": feats,
                            "ce": ce, "crop_slice": (start, len(all_desc))})
        if all_desc:
            p_all = field_model.predict_proba(
                np.stack(all_desc))[:, 1]
        else:
            p_all = np.array([])
        fmax, Xfs = [], []
        for ii, d in enumerate(per_img):
            a, b = d["crop_slice"]
            p = p_all[a:b] if b > a else np.array([0.0])
            fm = float(p.max())
            top2 = float(np.mean(sorted(p, reverse=True)[:2]))
            fmax.append(fm)
            Xfs.append([fm, top2, d["un"], d["rf_p"]] +
                       [d["feats"][k] for k in FORENSIC_FEATURES] +
                       [float(d["ce"]["rule_violations"]),
                        float(d["ce"]["rule_checked"])])
        fused_p = fusion.predict_proba(np.array(Xfs, dtype=np.float32))[:, 1]
        return {
            "fused_accuracy": round(float(
                ((fused_p >= 0.5).astype(int) == y_test).mean()), 3),
            "field_max_accuracy": round(float(
                ((np.array(fmax) >= 0.5).astype(int) == y_test).mean()), 3),
            "n": len(y_test)}

    def _recomp(q):
        from PIL import Image

        def f(im):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return f

    def _crop(im):
        w, h = im.size
        cw, ch = int(w * 0.95), int(h * 0.95)
        return im.crop(((w - cw) // 2, (h - ch) // 2,
                        (w + cw) // 2, (h + ch) // 2)).resize((w, h))

    metrics["robustness_test"] = []
    for tag, tr in [("jpeg_q90", _recomp(90)), ("jpeg_q70", _recomp(70)),
                    ("jpeg_q50", _recomp(50)), ("jpeg_q30", _recomp(30)),
                    ("centre_crop_95pct", _crop)]:
        r = score_transformed(tr)
        r["condition"] = tag
        metrics["robustness_test"].append(r)
        print(f"robustness {tag}: fused={r['fused_accuracy']:.3f} "
              f"field_max={r['field_max_accuracy']:.3f}", flush=True)

    (RESULTS_DIR / "metrics_v3.json").write_text(json.dumps(metrics, indent=2))
    print(f"evaluate_v3 done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
