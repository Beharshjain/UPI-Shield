"""Evaluate everything, honestly — v2.

Runs on test (templates A+B+C) and gen_test (template D, unseen
layout) for BOTH model variants (RGB-only and ELA-augmented), and
writes results/:
  * classification_report.txt — sklearn reports, binary + tamper-type
    + difficulty, for test and gen_test, CNN-only and fused, plus a
    variants comparison block
  * metrics.json — every number in the README's results table, plus
    "variants" (rgb vs ela on both splits), "winner", and "naming"
    (tamper-type exact accuracy from the classifier head vs from
    src/naming.py's evidence-based naming, per type)
  * tamper_type_accuracy.csv / difficulty_accuracy.csv
  * robustness.csv — CNN-only AND fused accuracy when test images
    are JPEG re-saved at q90/70/50/30 and centre-cropped 95%
  * confusion_matrix.png, calibration.png
  * ocr_accuracy.json — field-level OCR accuracy, only if Tesseract
    is actually installed (never from ground truth)

The winner (best fused accuracy on the unseen layout D, test
accuracy as tie-break) is copied to results/best_model.keras and
results/fusion_model.joblib, and its history to history.csv, so the
app, the API and the notebooks all use the winning variant. The
selection itself used gen_test — that is stated in the README,
because picking a model on the test you report is a form of tuning.

Thresholds for the Uncertain band come from the config and are
*validated* on val (uncertain rate reported), never tuned on test.

Run from the repo root:
    python -m src.evaluate
"""
import io
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    BINARY_CLASSES, DIFFICULTIES, FUSION_HIGH, FUSION_LOW, FUSION_PATH,
    FUSION_ELA_PATH, FUSION_RGB_PATH, IMG_H, IMG_W, MANIFEST,
    MODEL_ELA_PATH, MODEL_PATH, MODEL_RGB_PATH, MULTI_CLASSES,
    RAW_DIR, RESULTS_DIR,
)
from src.features_ela import ela_image  # noqa: E402
from src.forensics import FORENSIC_FEATURES, forensic_features  # noqa: E402
from src.gradcam import gradcam_heatmap  # noqa: E402
from src.model import load_image, preprocess_pil  # noqa: E402
from src.naming import name_tamper  # noqa: E402
from src.ocr import ocr_fields_and_boxes  # noqa: E402
from src.predict import FEATURE_ORDER, verdict_from_score  # noqa: E402
from src.rules import run_rule_checks  # noqa: E402
from src.train import (  # noqa: E402
    fields_from_row, forensic_matrix, fusion_features, load_manifest,
    make_dataset,
)

ROOT = Path(__file__).resolve().parents[1]


def cnn_predict(model, df, variant):
    """CNN probs for a split. ELA variant gets [rgb, ela] inputs."""
    if variant == "rgb":
        return model.predict(make_dataset(df), verbose=0)
    arrs, elas = [], []
    for _, row in df.iterrows():
        im = load_image(RAW_DIR / row["filename"])
        arrs.append(preprocess_pil(im)[0])
        elas.append(preprocess_pil(ela_image(im))[0])
    arrs = np.stack(arrs)
    elas = np.stack(elas)
    outs = [np.zeros((len(df), 2)), np.zeros((len(df), len(MULTI_CLASSES))),
            np.zeros((len(df), 4))]
    for i in range(0, len(df), 64):
        b, t, d = model.predict(
            [arrs[i:i + 64], elas[i:i + 64]], verbose=0)
        outs[0][i:i + 64], outs[1][i:i + 64], outs[2][i:i + 64] = b, t, d
    return tuple(outs)


def build_features(binary, tamper, df, X_for):
    """Fusion feature matrix (CNN probs + cached forensic + rules)."""
    return fusion_features(binary, tamper, X_for)


def binary_metrics(y, p, name):
    pred = (p >= 0.5).astype(int)
    return {
        f"{name}_accuracy": float(accuracy_score(y, pred)),
        f"{name}_precision": float(precision_score(y, pred, zero_division=0)),
        f"{name}_recall": float(recall_score(y, pred, zero_division=0)),
        f"{name}_f1": float(f1_score(y, pred, zero_division=0)),
        f"{name}_roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
    }


def verdict_breakdown(y, fused_score):
    verdicts = [verdict_from_score(s) for s in fused_score]
    out = {}
    for v in ["Likely Genuine", "Likely Tampered", "Uncertain — manual check"]:
        out[f"verdict_{v}"] = int(sum(1 for x in verdicts if x == v))
    decided = [(yy, vv) for yy, vv in zip(y, verdicts)
               if vv != "Uncertain — manual check"]
    if decided:
        acc = sum(1 for yy, vv in decided
                  if (yy == 1) == (vv == "Likely Tampered")) / len(decided)
        out["verdict_decided_accuracy"] = float(acc)
        out["verdict_decided_n"] = len(decided)
    return out


def calibration(y, p, n_bins=5):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    rows = []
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


def evaluate_naming(model, df, tamper, variant):
    """Tamper-type exact accuracy: classifier head vs evidence naming.

    Naming uses REAL OCR (one Tesseract pass per image via
    ocr_fields_and_boxes) + ELA localisation + Grad-CAM localisation
    (Grad-CAM only for images where rules/ELA/head did not already
    name with confidence — it is the slowest signal). Returns
    (per_type_rows, overall_head, overall_named, method_counts).
    """
    head_names = [MULTI_CLASSES[i] for i in tamper.argmax(1)]
    named, methods = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        if row["label"] == "genuine":
            named.append("genuine")
            methods.append("genuine")
            continue
        img = load_image(RAW_DIR / row["filename"])
        fields, boxes = ocr_fields_and_boxes(img)
        checks, _ = run_rule_checks(fields)
        name, method, _ = name_tamper(
            img, fields, checks, tamper[i], MULTI_CLASSES,
            word_boxes=boxes, heatmap=None)
        if method == "head":
            # One more chance: Grad-CAM localisation before accepting
            # the head's (often wrong) answer.
            from src.predict import model_inputs
            _inputs = model_inputs(model, img)
            _arr = _inputs[0] if isinstance(_inputs, list) else _inputs
            _ela = _inputs[1] if isinstance(_inputs, list) else None
            heat = gradcam_heatmap(model, _arr, head="binary", class_idx=1,
                                   ela_array=_ela)
            name2, method2, _ = name_tamper(
                img, fields, checks, tamper[i], MULTI_CLASSES,
                word_boxes=boxes, heatmap=heat)
            if method2 != "head":
                name, method = name2, method2
        named.append(name)
        methods.append(method)
    rows = []
    for t in MULTI_CLASSES[1:]:
        sub = df[df["tamper_type"] == t]
        if len(sub) == 0:
            continue
        pos = [df.index.get_loc(i) for i in sub.index]
        rows.append({
            "tamper_type": t, "n": int(len(sub)),
            "head_exact_accuracy": round(
                float(np.mean([head_names[p] == t for p in pos])), 3),
            "named_exact_accuracy": round(
                float(np.mean([named[p] == t for p in pos])), 3),
        })
    tampered_idx = [i for i, (_, r) in enumerate(df.iterrows())
                    if r["label"] == "tampered"]
    overall_head = float(np.mean(
        [head_names[i] == df.iloc[i]["tamper_type"]
         for i in tampered_idx])) if tampered_idx else 0.0
    overall_named = float(np.mean(
        [named[i] == df.iloc[i]["tamper_type"]
         for i in tampered_idx])) if tampered_idx else 0.0
    from collections import Counter
    method_counts = dict(Counter(
        m for m, (_, r) in zip(methods, df.iterrows())
        if r["label"] == "tampered"))
    return rows, overall_head, overall_named, method_counts


def robustness(model, fusion, df, X_for, variant):
    """Accuracy under re-compression and centre-crop, CNN + fused."""
    imgs, labels = [], []
    for _, row in df.iterrows():
        imgs.append(load_image(RAW_DIR / row["filename"]))
        labels.append(int(row["binary"]))
    labels = np.array(labels)
    out = []

    def run(transformed, tag):
        arr = np.stack([
            tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.image.resize(
                    np.asarray(im.convert("RGB"), dtype=np.float32),
                    [IMG_H, IMG_W]).numpy())
            for im in transformed])
        if variant == "rgb":
            binary, tamper, _ = model.predict(arr, batch_size=32, verbose=0)
        else:
            ela_arr = np.stack([
                tf.keras.applications.mobilenet_v2.preprocess_input(
                    tf.image.resize(
                        np.asarray(ela_image(im.convert("RGB")),
                                   dtype=np.float32),
                        [IMG_H, IMG_W]).numpy())
                for im in transformed])
            binary, tamper, _ = model.predict(
                [arr, ela_arr], batch_size=32, verbose=0)
        cnn_pred = (binary[:, 1] >= 0.5).astype(int)
        # Fused: forensic stats recomputed on the transformed images;
        # rule flags are text-based, unchanged by the transform, so
        # each row keeps its own cached rule columns.
        Xf = []
        for im in transformed:
            feats = forensic_features(im)
            Xf.append([feats[k] for k in FORENSIC_FEATURES] + [0.0, 0.0])
        Xf = np.array(Xf, dtype=np.float32)
        Xf[:, -2:] = X_for[:, -2:]
        X = fusion_features(binary, tamper, Xf)
        fused_p = fusion.predict_proba(X)[:, 1]
        fused_pred = (fused_p >= 0.5).astype(int)
        out.append({"condition": tag,
                    "cnn_accuracy": round(
                        float(accuracy_score(labels, cnn_pred)), 4),
                    "fused_accuracy": round(
                        float(accuracy_score(labels, fused_pred)), 4),
                    "accuracy": round(
                        float(accuracy_score(labels, fused_pred)), 4),
                    "n": len(labels)})

    for q in [90, 70, 50, 30]:
        recomp = []
        for im in imgs:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            recomp.append(Image.open(buf).convert("RGB"))
        run(recomp, f"jpeg_q{q}")
    cropped = []
    for im in imgs:
        w, h = im.size
        cw, ch = int(w * 0.95), int(h * 0.95)
        c = im.crop(((w - cw) // 2, (h - ch) // 2,
                     (w + cw) // 2, (h + ch) // 2))
        cropped.append(c.resize((w, h)))
    run(cropped, "centre_crop_95pct")
    return out


def ocr_accuracy(df, n=120):
    """Field-level OCR accuracy on a sample — only if Tesseract exists."""
    from src.ocr import OCR_AVAILABLE, ocr_fields
    if not OCR_AVAILABLE:
        return {"available": False,
                "note": "tesseract not installed; OCR accuracy not measured"}
    sample = df.sample(n=min(n, len(df)), random_state=42)
    hits = {"utr": [0, 0], "amount": [0, 0], "date": [0, 0]}
    for _, row in sample.iterrows():
        img = load_image(RAW_DIR / row["filename"])
        fields, _ = ocr_fields(img)
        for key, shown_col in [("utr", "shown_utr"),
                               ("amount", "shown_amount"),
                               ("date", "shown_date")]:
            hits[key][1] += 1
            got = str(fields.get(key, "")).replace(",", "").replace("\u20b9", "")
            want = str(row[shown_col]).replace(",", "").replace("\u20b9", "")
            if got and got in want or want in got and got:
                hits[key][0] += 1
    return {"available": True, "n": int(len(sample)),
            **{k: round(v[0] / v[1], 3) for k, v in hits.items()}}


def evaluate_split(model, fusion, df, tag, X_for, variant, naming=True):
    binary, tamper, diff = cnn_predict(model, df, variant)
    y = df["binary"].values
    cnn_p = binary[:, 1]
    X = build_features(binary, tamper, df, X_for)
    fused_p = fusion.predict_proba(X)[:, 1] if fusion is not None else cnn_p
    m = {}
    m.update(binary_metrics(y, cnn_p, "cnn"))
    m.update(binary_metrics(y, fused_p, "fused"))
    m["n"] = int(len(df))
    m["n_tampered"] = int(y.sum())
    m["tamper_type_exact_accuracy"] = float(accuracy_score(
        df["tamper_idx"].values, tamper.argmax(1)))
    m["difficulty_accuracy"] = float(accuracy_score(
        df["diff_idx"].values, diff.argmax(1)))
    m.update(verdict_breakdown(y, fused_p))
    ece, bins = calibration(y, fused_p)
    m["fused_ece"] = ece
    m["calibration_bins"] = bins

    # Per-tamper-type breakdown: detection (fused binary recall for
    # the type) + exact naming (head vs evidence-based naming).
    # naming=False (val split) skips the OCR/Grad-CAM naming pass
    # and reports head exact accuracy only.
    if naming:
        naming_rows, overall_head, overall_named, method_counts = \
            evaluate_naming(model, df, tamper, variant)
        naming_by_type = {r["tamper_type"]: r for r in naming_rows}
        m["naming"] = {"overall_head_exact_accuracy": round(overall_head, 3),
                       "overall_named_exact_accuracy": round(overall_named, 3),
                       "method_counts": method_counts,
                       "per_type": naming_rows}
        m["tamper_type_exact_accuracy"] = round(overall_named, 3)
        m["head_tamper_type_exact_accuracy"] = round(overall_head, 3)
    else:
        m["naming"] = {}
        m["head_tamper_type_exact_accuracy"] = round(
            m["tamper_type_exact_accuracy"], 3)
        naming_by_type = {}
    rows = []
    for t in MULTI_CLASSES[1:]:
        sub = df[df["tamper_type"] == t]
        if len(sub) == 0:
            continue
        pos = [df.index.get_loc(i) for i in sub.index]
        det = float(((fused_p[pos] >= 0.5)).mean())
        nr = naming_by_type.get(t, {})
        head_exact = float((tamper[pos].argmax(1) ==
                            MULTI_CLASSES.index(t)).mean())
        rows.append({"tamper_type": t, "n": int(len(sub)),
                     "fused_detection_rate": round(det, 3),
                     "exact_type_accuracy": nr.get("named_exact_accuracy",
                                                   round(head_exact, 3)),
                     "head_exact_type_accuracy": nr.get(
                         "head_exact_accuracy", round(head_exact, 3))})
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / f"tamper_type_accuracy_{tag}.csv", index=False)
    m["per_tamper"] = rows

    rows = []
    for d in ["easy", "subtle", "hard"]:
        sub = df[df["difficulty"] == d]
        if len(sub) == 0:
            continue
        pos = [df.index.get_loc(i) for i in sub.index]
        rows.append({"difficulty": d, "n": int(len(sub)),
                     "fused_accuracy": round(
                         float(((fused_p[pos] >= 0.5).astype(int)
                                == y[pos]).mean()), 3),
                     "cnn_accuracy": round(
                         float(((cnn_p[pos] >= 0.5).astype(int)
                                == y[pos]).mean()), 3)})
    gen = df[df["label"] == "genuine"]
    pos = [df.index.get_loc(i) for i in gen.index]
    rows.append({"difficulty": "none (genuine)", "n": int(len(gen)),
                 "fused_accuracy": round(
                     float(((fused_p[pos] >= 0.5).astype(int)
                            == y[pos]).mean()), 3),
                 "cnn_accuracy": round(
                     float(((cnn_p[pos] >= 0.5).astype(int)
                            == y[pos]).mean()), 3)})
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / f"difficulty_accuracy_{tag}.csv", index=False)
    m["per_difficulty"] = rows

    m["per_template"] = {}
    for t in sorted(df["template"].unique()):
        sub = df[df["template"] == t]
        pos = [df.index.get_loc(i) for i in sub.index]
        m["per_template"][t] = round(float(
            ((fused_p[pos] >= 0.5).astype(int) == y[pos]).mean()), 3)

    report = [
        f"=== {tag} — CNN-only (binary) ===",
        classification_report(y, (cnn_p >= 0.5).astype(int),
                              target_names=BINARY_CLASSES),
        f"=== {tag} — FUSED (binary) ===",
        classification_report(y, (fused_p >= 0.5).astype(int),
                              target_names=BINARY_CLASSES),
        f"=== {tag} — tamper-type head (7-way) ===",
        classification_report(df["tamper_idx"].values, tamper.argmax(1),
                              target_names=MULTI_CLASSES, zero_division=0),
        f"=== {tag} — difficulty head (4-way) ===",
        classification_report(df["diff_idx"].values, diff.argmax(1),
                              target_names=DIFFICULTIES, zero_division=0),
        f"=== {tag} — fused confusion (rows=true, cols=pred) ===",
        str(confusion_matrix(y, (fused_p >= 0.5).astype(int))),
    ]
    return m, "\n".join(report), (binary, tamper, diff, fused_p)


def main():
    t0 = time.time()
    df = load_manifest()
    X_for_all, _ = forensic_matrix(df)
    for_idx = {f: i for i, f in enumerate(df["filename"])}
    X_for = {s: X_for_all[[for_idx[f] for f in
                           df[df["split"] == s]["filename"]]]
             for s in ["train", "val", "test", "gen_test"]}

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    gen_df = df[df["split"] == "gen_test"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    metrics = {}
    reports = []
    variant_summary = {}
    variant_full = {}  # (variant, tag) -> (metrics, report, cnn outputs)
    for variant, mpath, fpath in [
            ("rgb", MODEL_RGB_PATH, FUSION_RGB_PATH),
            ("ela", MODEL_ELA_PATH, FUSION_ELA_PATH)]:
        model = tf.keras.models.load_model(mpath)
        fusion = joblib.load(fpath) if Path(fpath).exists() else None
        variant_summary[variant] = {}
        for tag, split_df in [("test", test_df), ("gen_test", gen_df)]:
            m, rep, out = evaluate_split(model, fusion, split_df, tag,
                                         X_for[tag], variant)
            variant_full[(variant, tag)] = (m, rep, out)
            variant_summary[variant][tag] = {
                "cnn_accuracy": m["cnn_accuracy"],
                "fused_accuracy": m["fused_accuracy"],
                "fused_f1": m["fused_f1"],
                "fused_roc_auc": m["fused_roc_auc"],
                "fused_ece": m["fused_ece"],
                "named_exact_accuracy": m["tamper_type_exact_accuracy"],
                "head_exact_accuracy": m["head_tamper_type_exact_accuracy"],
            }
            reports.append(f"########## variant={variant} ##########\n" + rep)
            print(f"{variant} {tag}: fused acc={m['fused_accuracy']:.3f} "
                  f"cnn acc={m['cnn_accuracy']:.3f} "
                  f"fused AUC={m['fused_roc_auc']:.3f} "
                  f"named exact={m['tamper_type_exact_accuracy']:.3f}")
    metrics["variants"] = variant_summary

    # Winner: best fused accuracy on the unseen layout D; test fused
    # accuracy breaks ties. Selection used gen_test — see module
    # docstring and README.
    def _key(v):
        return (variant_summary[v]["gen_test"]["fused_accuracy"],
                variant_summary[v]["test"]["fused_accuracy"])
    winner = max(variant_summary, key=_key)
    metrics["winner"] = winner
    metrics["winner_selection"] = (
        "best fused accuracy on gen_test (unseen layout D); "
        "test fused accuracy as tie-break")
    print("winner:", winner)

    # Top-level numbers are the winner's already-computed metrics
    # (re-running naming would repeat hundreds of OCR passes for
    # identical numbers).
    model = tf.keras.models.load_model(
        MODEL_RGB_PATH if winner == "rgb" else MODEL_ELA_PATH)
    fusion = joblib.load(
        FUSION_RGB_PATH if winner == "rgb" else FUSION_ELA_PATH)
    for tag in ["test", "gen_test"]:
        metrics[tag], _, _ = variant_full[(winner, tag)]
    test_out = variant_full[(winner, "test")][2]
    metrics["naming"] = {
        "test": metrics["test"]["naming"],
        "gen_test": metrics["gen_test"]["naming"],
    }

    # Val: threshold validation (uncertain rate on data the fusion saw
    # in training is optimistic — reported as such). No naming pass.
    _, _, val_out = evaluate_split(model, fusion, val_df, "val",
                                   X_for["val"], winner, naming=False)
    metrics["val"] = {"uncertain_rate": float(np.mean([
        verdict_from_score(s) == "Uncertain — manual check"
        for s in val_out[3]]))}

    # The per-split CSVs were last written by whichever variant ran
    # last — rewrite them from the winner's stored metrics.
    for tag in ["test", "gen_test"]:
        pd.DataFrame(metrics[tag]["per_tamper"]).to_csv(
            RESULTS_DIR / f"tamper_type_accuracy_{tag}.csv", index=False)
        pd.DataFrame(metrics[tag]["per_difficulty"]).to_csv(
            RESULTS_DIR / f"difficulty_accuracy_{tag}.csv", index=False)

    # Robustness (CNN + fused) on the test split, winner variant.
    metrics["robustness_test"] = robustness(model, fusion, test_df,
                                            X_for["test"], winner)
    pd.DataFrame(metrics["robustness_test"]).to_csv(
        RESULTS_DIR / "robustness.csv", index=False)
    print("robustness:", metrics["robustness_test"])

    # OCR accuracy, if Tesseract is present.
    metrics["ocr"] = ocr_accuracy(test_df)
    print("ocr:", metrics["ocr"])

    (RESULTS_DIR / "classification_report.txt").write_text(
        "\n\n".join(
            [f"WINNER: {winner} ({metrics['winner_selection']})",
             f"VARIANTS: {json.dumps(variant_summary, indent=2)}"] + reports))
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Ship the winner as best_model.keras / fusion_model.joblib /
    # history.csv so the app, API and notebooks use it.
    shutil.copyfile(MODEL_RGB_PATH if winner == "rgb" else MODEL_ELA_PATH,
                    MODEL_PATH)
    shutil.copyfile(FUSION_RGB_PATH if winner == "rgb" else FUSION_ELA_PATH,
                    FUSION_PATH)
    shutil.copyfile(RESULTS_DIR / f"history_{winner}.csv",
                    RESULTS_DIR / "history.csv")

    # Plots: fused confusion (test) + calibration (test), winner.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, _, fused_p = test_out
    y = test_df["binary"].values
    cm = confusion_matrix(y, (fused_p >= 0.5).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(cm, cmap="Blues")
    ax[0].set_title("Fused confusion — test")
    ax[0].set_xticks([0, 1]); ax[0].set_yticks([0, 1])
    ax[0].set_xticklabels(BINARY_CLASSES); ax[0].set_yticklabels(BINARY_CLASSES)
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=16)
    bins = metrics["test"]["calibration_bins"]
    ax[1].plot([b["mean_score"] for b in bins],
               [b["frac_tampered"] for b in bins], "o-")
    ax[1].plot([0, 1], [0, 1], "--", color="grey")
    ax[1].set_xlabel("mean fused score"); ax[1].set_ylabel("fraction tampered")
    ax[1].set_title("Calibration — test (fused)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=120)
    fig.savefig(RESULTS_DIR / "calibration.png", dpi=120)
    print(f"evaluate done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
