"""Generate the v3 unseen-layout test set: template E only.

Template E (amount-last, orange accent, blue-grey background) is
NEVER trained on and was NEVER used to tune any v2/v3 decision —
it is the clean held-out generalisation test for v3. (Template D
was the v2 unseen test, so D is reported too, but D is no longer
uncontaminated: v2's design was tuned against it.)

Deliberately a SEPARATE script from src/generate_data.py, with its
own seed (123) and its own manifest (data/manifest_e.csv): the main
2,600-image dataset, its splits and its v2 numbers are untouched,
so v2-vs-v3 comparisons stay apples-to-apples.

Writes:
  * data/raw/e_test/*.png   (200 genuine + 200 tampered, template E)
  * data/manifest_e.csv     (same columns as data/manifest.csv)
  * data/field_boxes_e.json (generator-known field boxes per image,
    for audit — the v3 pipeline itself uses OCR boxes, not these)

Run from the repo root:  python -m src.generate_layout_e
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    N_GEN_GENUINE, N_GEN_TAMPERED, N_TAMPERED_PER_TYPE, RAW_DIR)
from src.generate_data import (  # noqa: E402
    apply_tamper, difficulty_for, random_payment, render_base)

SEED_E = 123
TEMPLATE_E = "E"


def _jsonable_boxes(boxes):
    out = {}
    for k, v in boxes.items():
        if isinstance(v, tuple) and len(v) == 4 and all(
                isinstance(x, (int, float)) for x in v):
            out[k] = [int(x) for x in v]
        elif isinstance(v, (int, float)):
            out[k] = v
    return out


def main():
    rng = random.Random(SEED_E)
    out_dir = RAW_DIR / "e_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, boxes_all = [], {}

    def add(img, label, tamper, difficulty, pay, shown, boxes, note=""):
        fname = f"e_test/{label}_{len(rows):04d}.png"
        img.save(RAW_DIR / fname)
        boxes_all[fname] = _jsonable_boxes(boxes)
        rows.append({
            "filename": fname, "split": "gen_test_e", "label": label,
            "tamper_type": tamper, "difficulty": difficulty,
            "template": TEMPLATE_E, "amount": pay["amount_str"],
            "amount_words": pay["amount_words"], "payee": pay["payee"],
            "utr": pay["utr"], "date": pay["date"], "time": pay["time"],
            "upi_id": pay["upi_id"],
            "shown_amount": shown.get("amount", pay["amount_str"]),
            "shown_utr": shown.get("utr", pay["utr"]),
            "shown_payee": shown.get("payee", pay["payee"]),
            "shown_date": shown.get("date", pay["date"]),
            "note": note,
        })

    for _ in range(N_GEN_GENUINE):
        pay = random_payment(rng)
        img, boxes = render_base(pay, rng, TEMPLATE_E)
        add(img, "genuine", "none", "none", pay, {}, boxes)
    tamper_cycle = []
    for t, n in N_TAMPERED_PER_TYPE.items():
        tamper_cycle += [t] * max(
            1, round(N_GEN_TAMPERED * n / sum(N_TAMPERED_PER_TYPE.values())))
    tamper_cycle = tamper_cycle[:N_GEN_TAMPERED]
    rng.shuffle(tamper_cycle)
    for tamper in tamper_cycle:
        pay = random_payment(rng)
        img, boxes = render_base(pay, rng, TEMPLATE_E)
        diff = difficulty_for(rng)
        img, note, shown = apply_tamper(img, pay, boxes, tamper, diff, rng)
        add(img, "tampered", tamper, diff, pay, shown, boxes, note)

    fieldnames = ["filename", "split", "label", "tamper_type", "difficulty",
                  "template", "amount", "amount_words", "payee", "utr",
                  "date", "time", "upi_id", "shown_amount", "shown_utr",
                  "shown_payee", "shown_date", "note"]
    manifest_e = Path(__file__).resolve().parents[1] / "data" / "manifest_e.csv"
    with open(manifest_e, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    boxes_path = Path(__file__).resolve().parents[1] / "data" / "field_boxes_e.json"
    boxes_path.write_text(json.dumps(boxes_all, indent=1))
    print("total:", len(rows))
    print("label:", Counter(r["label"] for r in rows))
    print("tamper:", Counter(r["tamper_type"] for r in rows
                             if r["label"] == "tampered"))
    print("difficulty (tampered):",
          Counter(r["difficulty"] for r in rows if r["label"] == "tampered"))
    print("manifest:", manifest_e)


if __name__ == "__main__":
    main()
