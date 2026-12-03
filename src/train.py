"""Train the detector, then the stacking (fusion) model — v2.

Step 1 — backbone features: a frozen MobileNetV2 (ImageNet) turns
each receipt into a 1280-dim feature vector, and a second pass over
the ELA image (see src/features_ela.py) gives a second 1280-dim
vector. Both are cached in results/features.npz (rgb_* and ela_*).
Step 2 — heads: Dense(128) + three softmax heads (binary /
tamper-type / difficulty) trained on the cached features, best
checkpoint on val binary accuracy. Two variants are trained:
  * rgb — heads on the 1280-dim RGB features only (the v1 model)
  * ela — heads on the 2560-dim concatenated RGB+ELA features
  The tamper head is trained with inverse-frequency sample weights:
  in v1 it never predicted utr_changed or date_changed at all.
Step 3 — fusion: a random forest over [CNN probs, forensic stats,
rule flags]. v2 trains it on OUT-OF-FOLD train predictions (3-fold:
heads re-trained on 2/3 of train, predicting the held-out 1/3) plus
val — v1 trained fusion on the 221-image val split only, which was
too small and covered only two layouts. Forensic + rule features are
computed once and cached (results/forensic_features.npz) since they
are the same for both variants. Test and gen_test stay untouched
until evaluate.py, which compares the two variants on the unseen
layout and picks the winner.

Run from the repo root:
    python -m src.train
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    BATCH_SIZE, DIFFICULTIES, EPOCHS, FUSION_ELA_PATH, FUSION_PATH,
    FUSION_RGB_PATH, IMG_H, IMG_W, MANIFEST, MODEL_ELA_PATH,
    MODEL_PATH, MODEL_RGB_PATH, MULTI_CLASSES, OOF_FOLDS, RAW_DIR,
    RESULTS_DIR,
)
from src.features_ela import ela_image  # noqa: E402
from src.forensics import FORENSIC_FEATURES, forensic_features  # noqa: E402
from src.model import (  # noqa: E402
    build_backbone, build_heads_model, build_model, build_model_ela,
    load_image,
)
from src.predict import FEATURE_ORDER  # noqa: E402
from src.rules import run_rule_checks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = RESULTS_DIR / "features.npz"
FORENSIC_CACHE_PATH = RESULTS_DIR / "forensic_features.npz"


def load_manifest():
    # UTRs are strings: a leading zero must survive (pandas would
    # otherwise read "011308523156" as the int 11308523156).
    df = pd.read_csv(MANIFEST, dtype={"utr": str, "shown_utr": str})
    df["binary"] = (df["label"] == "tampered").astype(int)
    df["tamper_idx"] = df["tamper_type"].map(
        {c: i for i, c in enumerate(MULTI_CLASSES)}).fillna(0).astype(int)
    df["diff_idx"] = df["difficulty"].map(
        {c: i for i, c in enumerate(DIFFICULTIES)}).astype(int)
    return df


def _decode(path, binary, tamper, diff):
    """MobileNetV2 preprocessing: [0,255] -> [-1,1]."""
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, [IMG_H, IMG_W])
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    return img, {"binary": binary, "tamper": tamper, "difficulty": diff}


def make_dataset(df):
    paths = [str(RAW_DIR / p) for p in df["filename"]]
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, df["binary"].values.astype(np.int32),
         df["tamper_idx"].values.astype(np.int32),
         df["diff_idx"].values.astype(np.int32)))
    ds = ds.map(lambda p, b, t, d: _decode(p, b, t, d),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def _backbone_features_chunked(backbone, pil_images):
    """GAP features for a list of PIL images, in chunks (RAM-safe)."""
    gap = tf.keras.layers.GlobalAveragePooling2D()
    outs = []
    for i in range(0, len(pil_images), 64):
        chunk = pil_images[i:i + 64]
        arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32)
                        for im in chunk])
        arr = tf.image.resize(arr, [IMG_H, IMG_W]).numpy()
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        outs.append(gap(backbone.predict(arr, verbose=0)).numpy())
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1280))


def extract_features(df):
    """Backbone features for every split, RGB and ELA (cached).

    Reuses results/features.npz when it matches the current manifest
    (same mtime and split sizes) so a re-run after a code fix does
    not redo the ~4 min of backbone passes.
    """
    mtime = MANIFEST.stat().st_mtime
    if FEATURES_PATH.exists():
        try:
            z = np.load(FEATURES_PATH, allow_pickle=True)
            ok = float(z["manifest_mtime"]) == mtime
            for split in ["train", "val", "test", "gen_test"]:
                n = len(df[df["split"] == split])
                ok = ok and z[f"rgb_{split}"].shape == (n, 1280) \
                    and z[f"ela_{split}"].shape == (n, 1280)
            if ok:
                print("backbone features cache hit")
                return {k: z[k] for k in
                        [f"{p}_{s}" for p in ("rgb", "ela")
                         for s in ("train", "val", "test", "gen_test")]}
        except Exception:  # noqa: BLE001 - fall through and recompute
            pass
    backbone = build_backbone()
    gap = tf.keras.layers.GlobalAveragePooling2D()
    feats = {}
    for split in ["train", "val", "test", "gen_test"]:
        sub = df[df["split"] == split]
        paths = [str(RAW_DIR / p) for p in sub["filename"]]
        ds = tf.data.Dataset.from_tensor_slices(paths)
        ds = ds.map(lambda p: _decode(p, 0, 0, 0)[0],
                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        feats[f"rgb_{split}"] = gap(backbone.predict(ds, verbose=0)).numpy()
        print(f"features rgb_{split}: {feats[f'rgb_{split}'].shape}")
        elas = [ela_image(load_image(p)) for p in paths]
        feats[f"ela_{split}"] = _backbone_features_chunked(backbone, elas)
        print(f"features ela_{split}: {feats[f'ela_{split}'].shape}")
    np.savez(FEATURES_PATH, manifest_mtime=mtime, **feats)
    return feats


def fields_from_row(row):
    """Receipt text as OCR would read it (perfect-OCR proxy).

    Uses the values actually SHOWN in the image (shown_*), not the
    true values — e.g. for an amount tamper, shown_amount is the
    edited figure while amount_words still says the old amount, so
    the amount-vs-words rule fires. Real OCR would read the same
    text with some error rate; the OCR accuracy is measured
    separately in evaluate.py when Tesseract is available.
    """
    return {
        "utr": str(row["shown_utr"]),
        "amount": str(row["shown_amount"]),
        "words": str(row["amount_words"]),
        "date": str(row["shown_date"]),
        "time": str(row["time"]),
        "upi_id": str(row["upi_id"]),
    }


def forensic_matrix(df):
    """Forensic + rule features for every row of df (cached on disk).

    Variant-independent, so computed once and shared by both fusion
    models and by evaluate.py. Cache is keyed on the manifest file's
    mtime, so regenerating the data invalidates it.
    Returns (X_for, filenames) where X_for columns are
    FORENSIC_FEATURES + [rule_violations, rule_checked].
    """
    mtime = MANIFEST.stat().st_mtime
    if FORENSIC_CACHE_PATH.exists():
        try:
            z = np.load(FORENSIC_CACHE_PATH, allow_pickle=True)
            if float(z["manifest_mtime"]) == mtime and \
                    list(z["filenames"]) == list(df["filename"]):
                print("forensic cache hit:", z["X_for"].shape)
                return z["X_for"], list(z["filenames"])
        except Exception:  # noqa: BLE001 - fall through and recompute
            pass
    rows, names = [], []
    for _, row in df.iterrows():
        img = load_image(RAW_DIR / row["filename"])
        feats = forensic_features(img)
        checks, violations = run_rule_checks(fields_from_row(row))
        checked = sum(1 for _, ok, _ in checks if ok is not None)
        rows.append([feats[k] for k in FORENSIC_FEATURES] +
                    [float(violations), float(checked)])
        names.append(row["filename"])
    X = np.array(rows, dtype=np.float32)
    np.savez(FORENSIC_CACHE_PATH, X_for=X,
             filenames=np.array(names), manifest_mtime=mtime)
    print("forensic matrix computed:", X.shape)
    return X, names


def fusion_features(cnn_binary, cnn_tamper, X_for):
    """[CNN binary prob, tamper probs, forensic+rule features]."""
    return np.concatenate(
        [cnn_binary[:, 1:2].astype(np.float32),
         cnn_tamper.astype(np.float32), X_for], axis=1)


def _tamper_sample_weights(y_tamper):
    """Inverse-frequency weights so the tamper head cannot collapse
    onto the frequent classes (v1 never predicted utr/date at all)."""
    counts = np.bincount(y_tamper, minlength=len(MULTI_CLASSES)).astype(float)
    counts[counts == 0] = 1.0
    w = len(y_tamper) / (len(MULTI_CLASSES) * counts)
    return w[y_tamper].astype(np.float32)


def train_heads(X, y_bin, y_tamper, y_diff, X_val, y_val, epochs=EPOCHS):
    """Train one heads model; returns (model, history, best val acc)."""
    heads = build_heads_model(input_dim=X.shape[1])
    ckpt_path = RESULTS_DIR / "heads_tmp.weights.h5"
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_binary_accuracy", mode="max",
        save_best_only=True, save_weights_only=True, verbose=0)
    sw = [np.ones(len(y_bin), dtype=np.float32),
          _tamper_sample_weights(y_tamper),
          np.ones(len(y_bin), dtype=np.float32)]
    hist = heads.fit(
        X, [y_bin, y_tamper, y_diff],
        validation_data=(X_val, [y_val[0], y_val[1], y_val[2]]),
        sample_weight=sw, epochs=epochs, batch_size=32,
        callbacks=[ckpt], verbose=0)
    heads.load_weights(ckpt_path)
    best = float(max(hist.history["val_binary_accuracy"]))
    return heads, hist, best


def main():
    t0 = time.time()
    df = load_manifest()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    print(f"train={len(train_df)} val={len(val_df)} "
          f"test={len(df[df['split'] == 'test'])} "
          f"gen_test={len(df[df['split'] == 'gen_test'])}")

    # ---- Step 1: backbone features, RGB + ELA (cached) ----
    feats = extract_features(df)
    X_for_all, _ = forensic_matrix(df)
    for_idx = {f: i for i, f in enumerate(df["filename"])}
    X_for = {s: X_for_all[[for_idx[f] for f in
                           df[df["split"] == s]["filename"]]]
             for s in ["train", "val", "test", "gen_test"]}

    def labels(sub):
        return (sub["binary"].values.astype(np.int32),
                sub["tamper_idx"].values.astype(np.int32),
                sub["diff_idx"].values.astype(np.int32))

    y_train = labels(train_df)
    y_val = labels(val_df)
    X_rgb = {"train": feats["rgb_train"], "val": feats["rgb_val"]}
    X_ela = {"train": np.concatenate([feats["rgb_train"], feats["ela_train"]], axis=1),
             "val": np.concatenate([feats["rgb_val"], feats["ela_val"]], axis=1)}

    results = {}
    for variant, X in [("rgb", X_rgb), ("ela", X_ela)]:
        # Resume guard: a variant whose artefacts already exist from
        # an interrupted run is skipped (features cache is keyed on
        # the manifest mtime, so regenerated data still retrains).
        _mpath = MODEL_RGB_PATH if variant == "rgb" else MODEL_ELA_PATH
        _fpath = FUSION_RGB_PATH if variant == "rgb" else FUSION_ELA_PATH
        if _mpath.exists() and _fpath.exists() and \
                (RESULTS_DIR / f"history_{variant}.csv").exists():
            print(f"[{variant}] artefacts exist — skipping (resume)")
            continue
        # ---- Step 2a: out-of-fold CNN probs on train (for fusion) ----
        oof_bin = np.zeros((len(train_df), 2), dtype=np.float32)
        oof_tam = np.zeros((len(train_df), len(MULTI_CLASSES)), dtype=np.float32)
        skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=42)
        for fold, (tr, ho) in enumerate(skf.split(X["train"], y_train[0])):
            m, _, best = train_heads(
                X["train"][tr], y_train[0][tr], y_train[1][tr], y_train[2][tr],
                X["val"], y_val)
            b, t, _ = m.predict(X["train"][ho], verbose=0)
            oof_bin[ho], oof_tam[ho] = b, t
            print(f"[{variant}] OOF fold {fold}: val binary acc={best:.3f}")
        # ---- Step 2b: final heads on the full train split ----
        heads, hist, best = train_heads(
            X["train"], y_train[0], y_train[1], y_train[2], X["val"], y_val)
        print(f"[{variant}] final heads best val binary acc: {best:.3f}")
        hist_df = pd.DataFrame(hist.history)
        hist_df.to_csv(RESULTS_DIR / f"history_{variant}.csv", index=False)

        # ---- Assemble the end-to-end model and save it ----
        full = build_model() if variant == "rgb" else build_model_ela()
        for layer in full.layers:
            if layer.name in ("features_dense", "binary", "tamper",
                              "difficulty"):
                layer.set_weights(heads.get_layer(layer.name).get_weights())
        out_path = MODEL_RGB_PATH if variant == "rgb" else MODEL_ELA_PATH
        full.save(out_path)
        if variant == "rgb":
            vb, _, _ = full.predict(make_dataset(val_df), verbose=0)
            print("assembled rgb model val binary acc:",
                  round(float(accuracy_score(y_val[0], vb.argmax(1))), 3))
        else:
            # Two-input model: predict on [rgb, ela] image batches.
            from src.features_ela import ela_image as _ela
            from src.model import preprocess_pil
            arrs, elas = [], []
            for _, row in val_df.iterrows():
                im = load_image(RAW_DIR / row["filename"])
                arrs.append(preprocess_pil(im)[0])
                elas.append(preprocess_pil(_ela(im))[0])
            vb2, _, _ = full.predict(
                [np.stack(arrs), np.stack(elas)], verbose=0)
            print("assembled ela model val binary acc:",
                  round(float(accuracy_score(y_val[0], vb2.argmax(1))), 3))

        # ---- Step 3: fusion on OOF-train + val ----
        val_bin, val_tam, _ = heads.predict(X["val"], verbose=0)
        X_fus_train = fusion_features(oof_bin, oof_tam, X_for["train"])
        X_fus_val = fusion_features(val_bin, val_tam, X_for["val"])
        X_fus = np.concatenate([X_fus_train, X_fus_val], axis=0)
        y_fus = np.concatenate([y_train[0], y_val[0]])
        fusion = RandomForestClassifier(n_estimators=300, random_state=42,
                                        class_weight="balanced_subsample",
                                        n_jobs=4)
        fusion.fit(X_fus, y_fus)
        fus_path = FUSION_RGB_PATH if variant == "rgb" else FUSION_ELA_PATH
        joblib.dump(fusion, fus_path)
        print(f"[{variant}] fusion trained on {len(y_fus)} rows "
              f"(OOF train + val), train acc="
              f"{accuracy_score(y_fus, fusion.predict(X_fus)):.3f}")
        importances = sorted(zip(FEATURE_ORDER, fusion.feature_importances_),
                             key=lambda kv: -kv[1])[:8]
        print(f"[{variant}] top fusion features:", importances)
        results[variant] = {"heads": heads, "fusion": fusion}
    print(f"total training time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
