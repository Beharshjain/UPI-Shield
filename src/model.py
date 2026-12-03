"""UPI Shield — detector model.

Architecture (chosen by experiment, see below):
  * Frozen MobileNetV2 backbone (ImageNet weights) -> global average
    pooling -> Dense(128) -> three softmax heads:
      binary     genuine vs tampered (2 classes)
      tamper     which tamper, genuine included (7 classes)
      difficulty none / easy / subtle / hard (4 classes)
  * The binary head is what the verdict uses; the other two heads are
    what the app *explains* with ("amount changed, subtle").

v2 adds an ELA-augmented variant (build_model_ela /
build_heads_model(input_dim=2560)): the same frozen backbone runs a
second time over the ELA image (the amplified JPEG re-save
difference — see src/features_ela.py), and the two 1280-dim feature
vectors are concatenated before the Dense(128) layer. The idea is
that the ELA view carries editing artefacts (re-typed glyphs,
pastes, double compression) in a layout-independent way, while the
RGB view carries layout. Both variants are trained and compared on
the unseen layout in src/evaluate.py; the winner is saved as
results/best_model.keras (see src/train.py). The ELA model has two
inputs (image, ela_image); src/predict.py feeds both.

Why a frozen backbone instead of a CNN trained from scratch?
A from-scratch CNN was tried first, thoroughly: GAP and Flatten
heads, BatchNorm/Dropout on and off, LR 1e-3/3e-3/1e-2, joint
multi-task and two-stage training. It sat at chance accuracy for 9
full epochs and could not overfit 64 images in 30 epochs — the
tamper signal is a few glyphs among mostly-white pixels, while every
image has different names, amounts and dates, and a small network
trained from scratch on 1,758 images cannot find it. A binary-only
probe on the same trunk did learn, which proved the data pipeline
was correct and the architecture was the problem. Frozen ImageNet
features + a linear head reached 78% test accuracy immediately
(logistic regression on MobileNetV2 features: val 0.77, test 0.78),
so the backbone carries the visual signal and only the heads are
trained here. The unseen-layout split stays near chance (0.53) —
reported honestly in the results; the rule checks are what transfer
across layouts, not the pixels.

Input preprocessing is MobileNetV2's own ([0,255] -> [-1,1]); see
preprocess_pil. The old per-image standardisation is gone with the
from-scratch model.
"""
import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import IMG_H, IMG_W, MULTI_CLASSES

LAST_CONV_LAYER = "out_relu"  # last conv block of MobileNetV2


def build_backbone(name="mobilenetv2_1.00_224"):
    # Distinct names per backbone: the ELA-augmented model holds TWO
    # backbones, and Keras refuses duplicate model names in one graph.
    backbone = tf.keras.applications.MobileNetV2(
        weights="imagenet", include_top=False,
        input_shape=(IMG_H, IMG_W, 3), name=name)
    backbone.trainable = False
    return backbone


def build_model():
    """End-to-end model: backbone (frozen) + GAP + Dense(128) + heads."""
    backbone = build_backbone()
    inputs = tf.keras.Input(shape=(IMG_H, IMG_W, 3), name="image")
    x = backbone(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(128, activation="relu",
                              name="features_dense")(x)
    binary = tf.keras.layers.Dense(2, activation="softmax", name="binary")(x)
    tamper = tf.keras.layers.Dense(len(MULTI_CLASSES), activation="softmax",
                                   name="tamper")(x)
    difficulty = tf.keras.layers.Dense(4, activation="softmax",
                                       name="difficulty")(x)
    model = tf.keras.Model(inputs, [binary, tamper, difficulty])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"binary": "sparse_categorical_crossentropy",
              "tamper": "sparse_categorical_crossentropy",
              "difficulty": "sparse_categorical_crossentropy"},
        loss_weights={"binary": 1.0, "tamper": 1.0, "difficulty": 0.5},
        metrics={"binary": "accuracy", "tamper": "accuracy",
                 "difficulty": "accuracy"},
    )
    return model


def build_model_ela():
    """End-to-end ELA-augmented model: two frozen backbones.

    Inputs: (image, ela_image) — both RGB, both MobileNetV2
    preprocessed. Each backbone -> GAP 1280-dim; concatenated 2560
    -> Dense(128) -> the same three heads. Layer names match
    build_heads_model(input_dim=2560) so trained weights copy across
    by name (see src/train.py).
    """
    backbone_rgb = build_backbone(name="mobilenetv2_rgb")
    backbone_ela = build_backbone(name="mobilenetv2_ela")
    inputs_rgb = tf.keras.Input(shape=(IMG_H, IMG_W, 3), name="image")
    inputs_ela = tf.keras.Input(shape=(IMG_H, IMG_W, 3), name="ela_image")
    x1 = tf.keras.layers.GlobalAveragePooling2D()(backbone_rgb(inputs_rgb))
    x2 = tf.keras.layers.GlobalAveragePooling2D()(backbone_ela(inputs_ela))
    x = tf.keras.layers.Concatenate(name="concat")([x1, x2])
    x = tf.keras.layers.Dense(128, activation="relu",
                              name="features_dense")(x)
    binary = tf.keras.layers.Dense(2, activation="softmax", name="binary")(x)
    tamper = tf.keras.layers.Dense(len(MULTI_CLASSES), activation="softmax",
                                   name="tamper")(x)
    difficulty = tf.keras.layers.Dense(4, activation="softmax",
                                       name="difficulty")(x)
    model = tf.keras.Model([inputs_rgb, inputs_ela],
                           [binary, tamper, difficulty])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"binary": "sparse_categorical_crossentropy",
              "tamper": "sparse_categorical_crossentropy",
              "difficulty": "sparse_categorical_crossentropy"},
        loss_weights={"binary": 1.0, "tamper": 1.0, "difficulty": 0.5},
        metrics={"binary": "accuracy", "tamper": "accuracy",
                 "difficulty": "accuracy"},
    )
    return model


def build_heads_model(input_dim=1280):
    """Heads-only model on cached backbone features.

    Input is the GAP output of the frozen backbone (1280-dim for the
    RGB-only variant, 2560-dim concatenated RGB+ELA for the
    ELA-augmented variant). The Dense(128) and head layers have the
    same names as in build_model / build_model_ela, so trained
    weights copy across by layer name (see src/train.py).
    """
    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = tf.keras.layers.Dense(128, activation="relu",
                              name="features_dense")(inputs)
    binary = tf.keras.layers.Dense(2, activation="softmax", name="binary")(x)
    tamper = tf.keras.layers.Dense(len(MULTI_CLASSES), activation="softmax",
                                   name="tamper")(x)
    difficulty = tf.keras.layers.Dense(4, activation="softmax",
                                       name="difficulty")(x)
    model = tf.keras.Model(inputs, [binary, tamper, difficulty])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"binary": "sparse_categorical_crossentropy",
              "tamper": "sparse_categorical_crossentropy",
              "difficulty": "sparse_categorical_crossentropy"},
        loss_weights={"binary": 1.0, "tamper": 1.0, "difficulty": 0.5},
        metrics={"binary": "accuracy", "tamper": "accuracy",
                 "difficulty": "accuracy"},
    )
    return model


def preprocess_pil(img):
    """PIL image -> MobileNetV2-preprocessed array (1, H, W, 3) in [-1, 1].

    The resize MUST use tf.image.resize, exactly like src/train.py's
    _decode: PIL's resize uses a different interpolation kernel, and
    this model is sensitive enough to it that the same image scores
    P(tampered)=0.2 via the tf.data path and 0.8 via the PIL path.
    That mismatch was caught by the app test (0/10 genuine correct)
    and fixed here — train, evaluate and the app now share one
    preprocessing path.
    """
    img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)  # [0, 255]
    arr = tf.image.resize(arr, [IMG_H, IMG_W]).numpy()
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, 0)


def load_image(path):
    return Image.open(path).convert("RGB")
