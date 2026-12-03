"""Error Level Analysis (ELA).

JPEG re-saves an image at a known quality and compares it with the
original. Regions that were edited after the last save compress
differently, so they light up in the difference image. A pasted block,
re-typed text or a double-compressed image all leave a different ELA
signature from a clean render.

Two outputs:
  * ela_image(img) -> an amplified difference image for display
  * ela_stats(img) -> numbers (mean, std, p95, max, fraction of pixels
    above a threshold) that the fusion model uses as features

ELA alone is not a verdict: a clean image re-saved once also has
non-zero error. That is why it is fused with the CNN, never used alone.
"""
import io

import numpy as np
from PIL import Image


def ela_image(img, quality=90):
    """Return the amplified ELA image (same size, RGB)."""
    img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(img, dtype=np.int16)
                  - np.asarray(resaved, dtype=np.int16)).astype(np.uint8)
    # Amplify so small differences are visible; clip at 255.
    amplified = np.clip(diff.astype(np.float32) * 8, 0, 255).astype(np.uint8)
    return Image.fromarray(amplified)


def ela_stats(img, quality=90):
    """Numeric ELA summary used as fusion features."""
    ela = ela_image(img, quality=quality)
    arr = np.asarray(ela, dtype=np.float32).mean(axis=2)  # grey ELA
    flat = arr.ravel()
    return {
        "ela_mean": float(flat.mean()),
        "ela_std": float(flat.std()),
        "ela_p95": float(np.percentile(flat, 95)),
        "ela_max": float(flat.max()),
        "ela_frac_high": float((flat > 40).mean()),
    }


def ela_heatmap_overlay(img, ela_img, alpha=0.45):
    """Blend the ELA image over the original for display."""
    base = img.convert("RGB").resize(ela_img.size)
    return Image.blend(base, ela_img.convert("RGB"), alpha)
