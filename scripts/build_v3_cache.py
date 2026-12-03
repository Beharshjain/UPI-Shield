"""Build the v3 feature cache: one OCR pass per image, then field
features. Run once from the repo root:

    python -m scripts.build_v3_cache

Writes results/v3_cache.json keyed by filename:
  fields      OCR-read receipt text
  word_boxes  Tesseract word boxes (for audit / naming)
  field_boxes OCR-located field boxes {amount,utr,date,name,method}
  per_field   per-field absolute forensic features (see
              src/field_features.py — only ever used as deviations
              from the receipt median)
  forensic    whole-image forensic features (for the recompressed
              signal in the v3 fusion)
  rule_violations / rule_checked  from the manifest shown_* values
              (perfect-OCR proxy, same convention as v2 train.py)

Covers the main manifest (train/val/test/gen_test, 2,600 images)
plus manifest_e (gen_test_e, 400 images). OCR is the slow step
(~0.6 s/image), so this runs SINGLE-THREADED on purpose: this VM
has 1.5 shared CPUs and 7 GB RAM, and 4 TF-importing workers plus
4 tesseract children thrashed it into swap (a 4-worker run was
killed for that reason). The script is also TF-FREE (no src.train
/ src.model imports — those pull in TensorFlow) so one process
stays small. Expect ~30 min for all 3,000 images; it resumes from
the existing cache file, so re-running is safe.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image

from src.config import MANIFEST, RAW_DIR, RESULTS_DIR
from src.forensics import FORENSIC_FEATURES, forensic_features
from src.naming import _field_boxes_from_ocr
from src.ocr import ocr_fields_and_boxes
from src.rules import run_rule_checks

MANIFEST_E = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"
CACHE_PATH = RESULTS_DIR / "v3_cache.json"


def fields_from_row(row):
    """Same perfect-OCR proxy as v2 train.py, inlined here so this
    script stays TensorFlow-free (src.train imports TF)."""
    return {
        "utr": str(row["shown_utr"]),
        "amount": str(row["shown_amount"]),
        "words": str(row["amount_words"]),
        "date": str(row["shown_date"]),
        "time": str(row["time"]),
        "upi_id": str(row["upi_id"]),
    }


def _one(filename, row):
    from src.field_features import field_base_features
    img = Image.open(RAW_DIR / filename).convert("RGB")
    fields, word_boxes = ocr_fields_and_boxes(img)
    field_boxes = _field_boxes_from_ocr(word_boxes)
    per_field, _ = field_base_features(
        img, boxes={k: tuple(v) for k, v in field_boxes.items()})
    feats = forensic_features(img)
    checks, violations = run_rule_checks(fields_from_row(row))
    checked = sum(1 for _, ok, _ in checks if ok is not None)
    return {
        "fields": {k: str(v) for k, v in fields.items()},
        "word_boxes": word_boxes,
        "field_boxes": {k: [int(x) for x in v]
                        for k, v in field_boxes.items()},
        "per_field": {f: {k: float(v) for k, v in d.items()}
                      for f, d in per_field.items()},
        "forensic": {k: float(feats[k]) for k in FORENSIC_FEATURES},
        "rule_violations": int(violations),
        "rule_checked": int(checked),
    }


def main():
    t0 = time.time()
    dfs = [pd.read_csv(MANIFEST, dtype={"utr": str, "shown_utr": str}),
           pd.read_csv(MANIFEST_E, dtype={"utr": str, "shown_utr": str})]
    df = pd.concat(dfs, ignore_index=True)
    jobs = [(r["filename"], r.to_dict()) for _, r in df.iterrows()]
    print(f"{len(jobs)} images to OCR", flush=True)
    out = {}
    if CACHE_PATH.exists():
        out = json.loads(CACHE_PATH.read_text())
        print(f"resuming: {len(out)} entries already cached", flush=True)
    done = 0
    for fname, row in jobs:
        if fname in out:
            continue
        out[fname] = _one(fname, row)
        done += 1
        if done % 100 == 0:
            print(f"  {done} new / {len(out)}/{len(jobs)}  "
                  f"{time.time()-t0:.0f}s", flush=True)
            CACHE_PATH.write_text(json.dumps(out))
    CACHE_PATH.write_text(json.dumps(out))
    print(f"cache written: {len(out)} entries in "
          f"{(time.time()-t0)/60:.1f} min -> {CACHE_PATH}", flush=True)


if __name__ == "__main__":
    main()
