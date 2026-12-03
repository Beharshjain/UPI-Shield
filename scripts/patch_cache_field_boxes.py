"""Patch results/v3_cache.json after the naming.py amount-token
fix (src/naming.py `_amount_token`): recompute field_boxes from
the already-cached OCR word boxes and recompute per_field features
from the images. No OCR re-run — the word boxes are unchanged.

Run from the repo root:  python -m scripts.patch_cache_field_boxes
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image

from src.config import RAW_DIR, RESULTS_DIR
from src.field_features import field_base_features
from src.naming import _field_boxes_from_ocr

CACHE_PATH = RESULTS_DIR / "v3_cache.json"


def main():
    t0 = time.time()
    cache = json.loads(CACHE_PATH.read_text())
    n_fixed = 0
    for i, (fn, e) in enumerate(cache.items()):
        boxes = _field_boxes_from_ocr(e["word_boxes"])
        old = e["field_boxes"]
        if boxes != {k: tuple(v) for k, v in old.items()}:
            n_fixed += 1
        img = Image.open(RAW_DIR / fn).convert("RGB")
        per_field, _ = field_base_features(
            img, boxes={k: tuple(v) for k, v in boxes.items()})
        e["field_boxes"] = {k: [int(x) for x in v]
                            for k, v in boxes.items()}
        e["per_field"] = {f: {k: float(v) for k, v in d.items()}
                          for f, d in per_field.items()}
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(cache)}  {time.time()-t0:.0f}s", flush=True)
    CACHE_PATH.write_text(json.dumps(cache))
    import collections
    cov = collections.Counter()
    for e in cache.values():
        for f in ["amount", "utr", "date", "name", "method"]:
            cov[f] += (f in e["field_boxes"])
    print(f"patched {len(cache)} entries ({n_fixed} boxes changed) in "
          f"{(time.time()-t0)/60:.1f} min")
    print("field coverage now:",
          {k: round(v / len(cache), 3) for k, v in cov.items()})


if __name__ == "__main__":
    main()
