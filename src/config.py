"""UPI Shield — configuration.

All paths are relative to the repo root so the project runs the same
on any machine. Images are synthetic (see src/generate_data.py):
no real payment screenshots, no real names, accounts or UTRs.

v2 changes (Dec 2026 — the generalisation fix; see README
"What changed in v2"):
  * Templates A, B AND C are now trained on; template D is the new
    unseen-layout test. Layout C joining training is deliberate:
    three randomised layouts teach layout-invariance, one held-out
    layout still measures it honestly.
  * Subtle tampers are oversampled: DIFFICULTY_MIX subtle 0.35 -> 0.70
    (their count doubles, 350 -> 700 in the main tampered set).
  * Train-split images get one random augmentation baked in at
    generation time (JPEG q30-95 / small crop / brightness-contrast
    jitter) so the CNN cannot memorise clean-render pixel positions.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Screenshot canvas (portrait phone ratio) and model input size.
CANVAS_W, CANVAS_H = 360, 640
IMG_H, IMG_W = 256, 144  # model input (H, W, 3); PIL resize is (W, H)

# Binary labels and the 7-way tamper-type labels (genuine + 6 types).
BINARY_CLASSES = ["genuine", "tampered"]
TAMPER_TYPES = [
    "amount_changed",
    "utr_changed",
    "name_changed",
    "date_changed",
    "pasted_block",
    "recompressed",
]
MULTI_CLASSES = ["genuine"] + TAMPER_TYPES
# Difficulty labels (genuine images, including recompressed hard
# negatives, carry difficulty "none").
DIFFICULTIES = ["none", "easy", "subtle", "hard"]

# Layout templates. A, B and C are trained on (each randomised per
# image, see src/generate_data.py); D is NEVER in train/val — it is
# the unseen-layout generalisation test. v1 used C as the held-out
# layout; C joins training in v2 and D takes its place.
# NOTE: round 3 of the v2 fix also trained on layouts E and F
# (tinted backgrounds, orange/burgundy accents). It did not improve
# the unseen-layout score (D fused 0.495 vs 0.500) and made the D
# failure mode worse (66% "Likely Tampered", 0 genuine correct,
# vs 86% "Uncertain" with the 3-layout model), so E/F were set
# aside and the shipped v2 model uses A/B/C only. See README.
TRAIN_TEMPLATES = ["A", "B", "C"]
GEN_TEMPLATE = "D"

# Pilot dataset size. Main set: 1,000 genuine + 1,000 tampered,
# plus 200 recompressed-genuine hard negatives.
N_GENUINE = 1000
N_TAMPERED_PER_TYPE = {
    "amount_changed": 200,
    "utr_changed": 180,
    "name_changed": 180,
    "date_changed": 160,
    "pasted_block": 140,
    "recompressed": 140,
}
N_RECOMPRESSED_GENUINE = 200  # hard negatives: genuine, JPEG re-saved
# Unseen-layout (template D) test set: 200 genuine + 200 tampered.
N_GEN_GENUINE = 200
N_GEN_TAMPERED = 200
# Difficulty mix inside each tamper type (fractions, sum to 1).
# v2: subtle doubled vs v1 (0.35 -> 0.70) — one-character tampers
# were the weakest spot (fused 0.441 on test in v1).
DIFFICULTY_MIX = {"easy": 0.20, "subtle": 0.70, "hard": 0.10}

SEED = 42
SPLIT = {"train": 0.80, "val": 0.10, "test": 0.10}

# Training-time augmentation baked into train-split images at
# generation time (see src/generate_data.py): with this probability
# a train image gets exactly one of JPEG re-save (q30-95), a small
# centre-crop (95-100%) resized back, or brightness/contrast jitter.
# Test / val / gen_test images are NEVER augmented.
TRAIN_AUG_PROB = 0.60
TRAIN_AUG_JPEG_Q = (30, 95)
TRAIN_AUG_CROP = (0.95, 1.00)
TRAIN_AUG_BRIGHTNESS = (0.85, 1.15)
TRAIN_AUG_CONTRAST = (0.90, 1.10)

# Training (heads on cached backbone features — each epoch is seconds).
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
# Folds for out-of-fold CNN predictions on the train split, used to
# train the fusion model without fitting it on the heads' own
# training predictions (v1 trained fusion on the 221-image val split
# only — too small and only two layouts).
OOF_FOLDS = 3

# Fusion / verdict thresholds (fused score = P(tampered)).
# Below the low threshold -> Likely Genuine, above the high one ->
# Likely Tampered, between them -> Uncertain (manual check).
# Thresholds are *validated* on the val split (see src/evaluate.py),
# not tuned on test.
FUSION_LOW = 0.35
FUSION_HIGH = 0.65

# Paths.
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST = DATA_DIR / "manifest.csv"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "best_model.keras"
FUSION_PATH = RESULTS_DIR / "fusion_model.joblib"
# Per-variant artefacts (see src/train.py / src/evaluate.py): the
# RGB-only and the ELA-augmented models are both trained and compared
# on the unseen layout; the winner is copied to MODEL_PATH.
MODEL_RGB_PATH = RESULTS_DIR / "model_rgb.keras"
MODEL_ELA_PATH = RESULTS_DIR / "model_ela.keras"
FUSION_RGB_PATH = RESULTS_DIR / "fusion_rgb.joblib"
FUSION_ELA_PATH = RESULTS_DIR / "fusion_ela.joblib"
# v3 artefacts (field-local + within-image consistency — the
# shipped model since Dec 2026; the v2 Keras models above are kept
# for comparison only). The v3 pipeline needs no TensorFlow.
FIELD_MODEL_V3_PATH = RESULTS_DIR / "field_model_v3.joblib"
CONSISTENCY_V3_PATH = RESULTS_DIR / "v3_consistency.joblib"
FUSION_V3_PATH = RESULTS_DIR / "fusion_v3.joblib"
SAMPLES_DIR = ROOT / "samples"
