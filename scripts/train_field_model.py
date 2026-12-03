"""v3 field classifier — compact descriptors of the field crop.

Why not a CNN here: a small Keras CNN on the 64x256x2 field crops
was started first (scripts/train_field_cnn.py) and killed after
~15 CPU-minutes without finishing ONE fold on this VM (1.5 shared
CPUs, TF without AVX512) — it was not CPU-feasible at this size.
The classifier below uses the SAME field crops (OCR box, background
normalised to white, unscaled on a fixed canvas — position removed,
font size and ink colour preserved) but summarises each crop into
~70 cheap descriptors instead of learning filters:

  * ink colour / amount (mean/std of dark pixels — the subtle
    redraws use (18,18,18) ink vs genuine (0,0,0); easy tampers
    use blue serif ink)
  * ink row/col profiles + a 4x8 ink grid (font weight and shape:
    serif vs sans, bold amount vs regular rows, size)
  * ELA inside vs outside the ink (edited text compresses
    differently from its own background)
  * edge strength, ink bounding-box height/width (font size)
  * field identity one-hot (amount is bold/large legitimately;
    rows are 14px — the model must calibrate per field)

One shared random forest over all fields (field one-hot included),
trained on train fields, with 3-fold cross_val_predict OOF scores
for the fusion — the same contract as the CNN script, so
scripts/evaluate_v3.py works unchanged. Output format matches
results/v3_field_scores.npz from the CNN script.

Run from the repo root:  python -m scripts.train_field_model
Writes results/field_model_v3.joblib, results/v3_field_scores.npz
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS_DIR  # noqa: E402
from src.field_features import FIELDS, crop_descriptors  # noqa: E402

CROPS_PATH = RESULTS_DIR / "field_crops.npz"
MODEL_PATH = RESULTS_DIR / "field_model_v3.joblib"
SCORES_PATH = RESULTS_DIR / "v3_field_scores.npz"
FIELD_IDX = {f: i for i, f in enumerate(FIELDS)}


def describe_all(X, idx):
    """Crops (N, 64, 256, 2) + [(file, field)] -> feature matrix."""
    base = np.stack([crop_descriptors(X[i]) for i in range(len(X))])
    onehot = np.zeros((len(X), len(FIELDS)), dtype=np.float32)
    for i, (_, f) in enumerate(idx):
        onehot[i, FIELD_IDX[f]] = 1.0
    return np.concatenate([base, onehot], axis=1)


def main():
    t0 = time.time()
    z = np.load(CROPS_PATH, allow_pickle=True)
    splits = {}
    for s in ["train", "val", "test", "gen_test", "gen_test_e"]:
        X = z[f"X_{s}"]
        y = z[f"y_{s}"]
        idx = [tuple(x) for x in z[f"idx_{s}"]]
        print(f"describing {s}: {len(y)} fields", flush=True)
        splits[s] = (describe_all(X, idx), y, idx)
    Xtr, ytr, idxtr = splits["train"]
    print(f"features: {Xtr.shape}", flush=True)

    def make_rf():
        return RandomForestClassifier(
            n_estimators=300, random_state=42,
            class_weight="balanced_subsample", n_jobs=2)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = cross_val_predict(make_rf(), Xtr, ytr, cv=skf,
                            method="predict_proba")[:, 1]
    print(f"OOF field AUC train: {roc_auc_score(ytr, oof):.3f}", flush=True)
    final = make_rf()
    final.fit(Xtr, ytr)
    joblib.dump(final, MODEL_PATH)

    scores = {"oof_train": oof.astype(np.float32),
              "idx_train": np.array(idxtr, dtype=object)}
    for split in ["val", "test", "gen_test", "gen_test_e"]:
        X, y, idx = splits[split]
        p = final.predict_proba(X)[:, 1]
        scores[f"pred_{split}"] = p.astype(np.float32)
        scores[f"y_{split}"] = y
        scores[f"idx_{split}"] = np.array(idx, dtype=object)
        print(f"field AUC {split}: {roc_auc_score(y, p):.3f} "
              f"(n={len(y)}, pos={int(y.sum())})", flush=True)
        # Per-field-type AUCs (which fields carry signal?).
        for f in FIELDS:
            m = np.array([ff == f for _, ff in idx])
            if m.sum() > 10 and y[m].sum() > 0 and y[m].sum() < m.sum():
                print(f"    {f}: AUC {roc_auc_score(y[m], p[m]):.3f} "
                      f"(n={int(m.sum())}, pos={int(y[m].sum())})", flush=True)
    np.savez(SCORES_PATH, **scores)
    importances = sorted(
        zip([f"f{i}" for i in range(Xtr.shape[1])],
            final.feature_importances_), key=lambda kv: -kv[1])[:10]
    print("top features:", [(k, round(float(v), 3)) for k, v in importances])
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
