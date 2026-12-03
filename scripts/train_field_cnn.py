"""Train the v3 field-crop CNN.

Each field (amount / UTR / date / payee name / method row) is
cropped from its OCR box, background-normalised to white, placed
unscaled on a fixed 256x64 canvas (RGB grey + ELA grey channels),
and scored: 1 if THIS field is the tampered one, 0 otherwise.
Recompressed images label every field 0 (the edit is global).
Crops are cached as uint8 in results/field_crops.npz (keyed on the
v3 OCR cache mtime) so retraining does not redo the OCR/ELA work.

Two-fold OOF: the field CNN is trained on each half of train and
predicts the other half, giving honest out-of-fold field scores
for the fusion (training the fusion on the final model's own train
scores would be optimistic). A final model is then trained on all
of train and scores val / test / gen_test (D) / gen_test_e (E).

Run from the repo root:  python -m scripts.train_field_cnn
Writes results/field_cnn_v3.keras, results/field_crops.npz,
results/v3_field_scores.npz (OOF train + final-model scores).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MANIFEST, RAW_DIR, RESULTS_DIR  # noqa: E402
from src.field_features import (  # noqa: E402
    CROP_H, CROP_W, FIELDS, TAMPER_TO_FIELD, field_crop_array)
from src.features_ela import ela_image  # noqa: E402

MANIFEST_E = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"
CACHE_PATH = RESULTS_DIR / "v3_cache.json"
CROPS_PATH = RESULTS_DIR / "field_crops.npz"
MODEL_PATH = RESULTS_DIR / "field_cnn_v3.keras"
SCORES_PATH = RESULTS_DIR / "v3_field_scores.npz"


def build_crops(df, cache):
    """Per-split uint8 crop arrays + labels + (file, field) index."""
    from PIL import Image
    out = {}
    for split in ["train", "val", "test", "gen_test", "gen_test_e"]:
        sub = df[df["split"] == split].reset_index(drop=True)
        Xs, ys, idx = [], [], []
        for _, row in sub.iterrows():
            img = Image.open(RAW_DIR / row["filename"]).convert("RGB")
            ela = np.asarray(ela_image(img), dtype=np.float32).mean(axis=2)
            boxes = cache[row["filename"]]["field_boxes"]
            want = TAMPER_TO_FIELD.get(row["tamper_type"])
            for f in FIELDS:
                if f not in boxes:
                    continue
                arr = field_crop_array(img, ela, tuple(boxes[f]))
                Xs.append((arr * 255).astype(np.uint8))
                ys.append(1 if want == f else 0)
                idx.append((row["filename"], f))
        out[split] = (np.stack(Xs), np.array(ys, dtype=np.int32), idx)
        print(f"crops {split}: {len(ys)} fields, "
              f"{int(np.sum(ys))} positive", flush=True)
    return out


def build_model():
    import tensorflow as tf
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(CROP_H, CROP_W, 2)),
        tf.keras.layers.Rescaling(1.0 / 255.0),
        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc")])
    return m


def _fit(X, y, Xv, yv, epochs=15):
    import tensorflow as tf
    m = build_model()
    n_pos = int(y.sum())
    cw = {0: 1.0, 1: len(y) / max(1, 2 * n_pos)}
    cb = [tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=4, restore_best_weights=True)]
    hist = m.fit(X, y, validation_data=(Xv, yv), epochs=epochs,
                 batch_size=64, class_weight=cw, callbacks=cb, verbose=0)
    return m, hist


def main():
    t0 = time.time()
    cache = json.loads(CACHE_PATH.read_text())
    cache_mtime = CACHE_PATH.stat().st_mtime
    df = pd.read_csv(MANIFEST, dtype={"utr": str, "shown_utr": str})
    df_e = pd.read_csv(MANIFEST_E, dtype={"utr": str, "shown_utr": str})
    df = pd.concat([df, df_e], ignore_index=True)

    if CROPS_PATH.exists():
        try:
            z = np.load(CROPS_PATH, allow_pickle=True)
            if float(z["cache_mtime"]) == cache_mtime:
                crops = {s: (z[f"X_{s}"], z[f"y_{s}"],
                             list(z[f"idx_{s}"]))
                         for s in ["train", "val", "test", "gen_test",
                                   "gen_test_e"]}
                print("field crops cache hit", flush=True)
            else:
                raise ValueError("stale")
        except Exception:  # noqa: BLE001 - rebuild on any cache problem
            crops = build_crops(df, cache)
            np.savez(CROPS_PATH, cache_mtime=cache_mtime,
                     **{f"X_{s}": v[0] for s, v in crops.items()},
                     **{f"y_{s}": v[1] for s, v in crops.items()},
                     **{f"idx_{s}": np.array(v[2], dtype=object)
                        for s, v in crops.items()})
    else:
        crops = build_crops(df, cache)
        np.savez(CROPS_PATH, cache_mtime=cache_mtime,
                 **{f"X_{s}": v[0] for s, v in crops.items()},
                 **{f"y_{s}": v[1] for s, v in crops.items()},
                 **{f"idx_{s}": np.array(v[2], dtype=object)
                    for s, v in crops.items()})

    Xtr, ytr, idxtr = crops["train"]
    Xval, yval, _ = crops["val"]
    # Two-fold OOF on train (stratified by field label).
    rng = np.random.RandomState(42)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds = [np.concatenate([pos[:len(pos) // 2], neg[:len(neg) // 2]]),
             np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])]
    oof = np.zeros(len(ytr), dtype=np.float32)
    for k in range(2):
        te = folds[k]
        tr = folds[1 - k]
        m, hist = _fit(Xtr[tr], ytr[tr], Xval, yval)
        oof[te] = m.predict(Xtr[te], batch_size=128, verbose=0).ravel()
        print(f"fold {k}: best val auc="
              f"{max(hist.history['val_auc']):.3f}", flush=True)
    # Final model on all of train.
    final, hist = _fit(Xtr, ytr, Xval, yval)
    print(f"final: best val auc={max(hist.history['val_auc']):.3f}",
          flush=True)
    final.save(MODEL_PATH)

    scores = {"oof_train": oof, "idx_train": np.array(idxtr, dtype=object)}
    for split in ["val", "test", "gen_test", "gen_test_e"]:
        X, y, idx = crops[split]
        p = final.predict(X, batch_size=128, verbose=0).ravel()
        scores[f"pred_{split}"] = p.astype(np.float32)
        scores[f"y_{split}"] = y
        scores[f"idx_{split}"] = np.array(idx, dtype=object)
        from sklearn.metrics import roc_auc_score
        print(f"field AUC {split}: "
              f"{roc_auc_score(y, p):.3f} (n={len(y)}, "
              f"pos={int(y.sum())})", flush=True)
    np.savez(SCORES_PATH, **scores)
    print(f"done in {(time.time()-t0)/60:.1f} min; model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
