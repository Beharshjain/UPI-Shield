"""Forensic (non-CNN) features for a receipt image.

A CNN looks at shapes and textures; these features look at the
compression and noise statistics that editing leaves behind:
  * ELA stats (from src/features_ela.py) — regions edited after the
    last JPEG save compress differently.
  * block_score — JPEG works in 8x8 blocks. Re-saving, pasting or
    re-typing changes the step between neighbouring blocks relative
    to the step inside a block. Score = mean |gradient| across block
    boundaries minus mean |gradient| inside blocks.
  * noise residual — the image minus a blurred copy of itself.
    A pasted region usually has different sensor/print noise; a
    re-typed digit has almost none. Report std / mean-abs / p95.
  * dct_hf_ratio — fraction of DCT energy in the highest-frequency
    quarter. Heavy re-compression kills high frequencies; a fresh
    paste adds them.

These are cheap, deterministic and explainable, and they are the
tabular half of the stacking classifier (CNN scores + these stats +
rule-check flags). They are features, not verdicts: a clean image
that was legitimately re-saved once also has non-zero values.
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy.fft import dctn

from src.features_ela import ela_stats


def block_score(grey):
    """8x8 JPEG block-boundary artefact score (higher = blockier)."""
    g = grey.astype(np.float32)
    # Horizontal gradients: columns 7->8, 15->16, ... are block edges.
    gx = np.abs(np.diff(g, axis=1))
    edge_cols = [c for c in range(gx.shape[1]) if (c + 1) % 8 == 0]
    mask = np.zeros(gx.shape[1], dtype=bool)
    mask[edge_cols] = True
    edge = gx[:, mask].mean() if mask.any() else 0.0
    interior = gx[:, ~mask].mean() if (~mask).any() else 0.0
    gy = np.abs(np.diff(g, axis=0))
    edge_rows = [r for r in range(gy.shape[0]) if (r + 1) % 8 == 0]
    mask_r = np.zeros(gy.shape[0], dtype=bool)
    mask_r[edge_rows] = True
    edge_v = gy[mask_r, :].mean() if mask_r.any() else 0.0
    interior_v = gy[~mask_r, :].mean() if (~mask_r).any() else 0.0
    return float(((edge - interior) + (edge_v - interior_v)) / 2.0)


def noise_stats(img):
    """High-pass residual stats (image minus blurred image)."""
    grey = np.asarray(img.convert("L"), dtype=np.float32)
    blurred = np.asarray(
        img.convert("L").filter(ImageFilter.GaussianBlur(radius=2)),
        dtype=np.float32)
    resid = grey - blurred
    flat = np.abs(resid).ravel()
    return {
        "noise_std": float(resid.std()),
        "noise_mean_abs": float(flat.mean()),
        "noise_p95": float(np.percentile(flat, 95)),
    }


def dct_hf_ratio(img):
    """Fraction of DCT energy in the top-frequency quarter.

    Computed on a downscaled copy (180x90): the frequency *ratio* is
    what matters, and full-size DCT would make evaluation slow.
    """
    small = img.convert("L").resize((180, 90))
    grey = np.asarray(small, dtype=np.float32)
    grey = grey - grey.mean()
    d = dctn(grey, norm="ortho")
    energy = d ** 2
    h, w = energy.shape
    hf = energy[h // 2:, w // 2:].sum()
    total = energy.sum() + 1e-9
    return float(hf / total)


def forensic_features(img):
    """All forensic features for one PIL image -> dict of floats."""
    img = img.convert("RGB")
    feats = ela_stats(img)
    grey = np.asarray(img.convert("L"), dtype=np.float32)
    feats["block_score"] = block_score(grey)
    feats.update(noise_stats(img))
    feats["dct_hf_ratio"] = dct_hf_ratio(img)
    return feats


FORENSIC_FEATURES = [
    "ela_mean", "ela_std", "ela_p95", "ela_max", "ela_frac_high",
    "block_score", "noise_std", "noise_mean_abs", "noise_p95",
    "dct_hf_ratio",
]
