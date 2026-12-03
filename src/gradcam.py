"""Grad-CAM: show *where* the model got suspicious.

Takes the gradient of the predicted class score (binary head, class
"tampered", or the tamper head's predicted type) with respect to the
last convolutional feature map of the frozen MobileNetV2 backbone
("out_relu"), and weights the feature maps into a heatmap. Overlaid
on the receipt, a hot region over the amount, UTR or pasted block
means the model is looking at the edited field; a hot region over
the border or the status bar means the prediction is not trustworthy
even when the confidence is high.

The backbone is a nested model inside the end-to-end model, so the
gradient model is built from the backbone's "out_relu" output and
the head output directly.

Run from the repo root:
    python -m src.gradcam --image data/raw/test/tampered_0001.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODEL_PATH  # noqa: E402
from src.model import LAST_CONV_LAYER, load_image, preprocess_pil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def gradcam_heatmap(model, img_array, head="binary", class_idx=1,
                    ela_array=None):
    """Heatmap (H, W) in [0, 1] for the given head/class.

    The backbone is a nested model, so its "out_relu" output tensor
    is not connected to the outer model's input. Instead the conv
    output is produced by a sub-model built from the backbone's own
    input, and the remaining layers (GAP -> Dense(128) -> head) are
    applied to it by hand inside the tape — the same pattern as the
    CovidLens Grad-CAM — so the score is connected to conv_out.

    ELA variant: the end-to-end model has TWO backbones (RGB + ELA)
    whose GAP outputs are concatenated before Dense(128). Pass the
    preprocessed ELA image as ela_array and the ELA branch is held
    at its computed features while the gradient is taken through the
    RGB branch only.
    """
    backbones = [l for l in model.layers
                 if isinstance(l, tf.keras.Model)]
    backbone = backbones[0]
    conv_model = tf.keras.Model(
        backbone.input, backbone.get_layer(LAST_CONV_LAYER).output)
    layer_names = [l.name for l in model.layers]
    gap = model.get_layer("gap") if "gap" in layer_names else None
    dense = model.get_layer("features_dense")
    head_layer = model.get_layer(head)
    concat = model.get_layer("concat") if "concat" in layer_names else None
    if concat is not None:
        if ela_array is None:
            raise ValueError("ELA model needs ela_array for Grad-CAM")
        ela_backbone = backbones[1]
        ela_gap = tf.keras.layers.GlobalAveragePooling2D()(
            ela_backbone(ela_array))
    with tf.GradientTape() as tape:
        conv_out = conv_model(img_array)
        if gap is not None:
            x = gap(conv_out)
        else:
            x = tf.keras.layers.GlobalAveragePooling2D()(conv_out)
        if concat is not None:
            x = concat([x, ela_gap])
        x = dense(x)
        preds = head_layer(x)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1)).numpy()
    heatmap = np.tensordot(conv_out[0].numpy(), weights, axes=(2, 0))
    heatmap = np.maximum(heatmap, 0)
    heatmap /= heatmap.max() + 1e-8
    return heatmap


def overlay(original_pil, heatmap, alpha=0.45):
    import matplotlib.cm as cm
    heat = np.uint8(255 * heatmap)
    colour = cm.jet(heat)[..., :3]
    colour = (colour * 255).astype(np.uint8)
    from PIL import Image
    colour_img = Image.fromarray(colour).resize(original_pil.size)
    return Image.blend(original_pil.convert("RGB"), colour_img, alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model = tf.keras.models.load_model(MODEL_PATH)
    img = load_image(args.image)
    arr = preprocess_pil(img)
    ela_arr = None
    if len(model.inputs) == 2:
        from src.features_ela import ela_image
        ela_arr = preprocess_pil(ela_image(img))
    binary, tamper, _ = model.predict(
        [arr, ela_arr] if ela_arr is not None else arr, verbose=0)
    cls = int(np.argmax(binary[0]))
    heat = gradcam_heatmap(model, arr, head="binary", class_idx=cls,
                           ela_array=ela_arr)
    out = overlay(img, heat)
    path = Path(args.out or ROOT / "results" / "gradcam_sample.png")
    out.save(path)
    print(f"binary={binary[0]}, tamper={tamper[0]} -> {path}")


if __name__ == "__main__":
    main()
