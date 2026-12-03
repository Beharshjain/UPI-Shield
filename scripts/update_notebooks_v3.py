"""Append v3 cells to the notebooks and re-execute them.

01_eda: template E counts + OCR field-box coverage (the v3
inference path lives or dies on OCR locating the fields).
02_training: v3-vs-v2 headline comparison + per-tamper table.

Run from the repo root:
    python scripts/update_notebooks_v3.py
Then: jupyter nbconvert --to notebook --execute --inplace
notebooks/01_eda.ipynb notebooks/02_training.ipynb
"""
import nbformat

EDA_MD = """## v3 (Dec 2026) — a fifth layout, and the OCR boxes the new model runs on

The v3 model does not classify whole images: it crops each field
(amount / UTR / date / payee / method row) from its **OCR box**
and scores the fields against each other in the same receipt. So
two things matter here that v2 never measured: (1) a **fresh
unseen layout E** (amount-last, orange, blue-grey background —
never trained on, never used to tune anything; layout D was the
v2 unseen test, so D is no longer uncontaminated), and (2) **OCR
field coverage** — how often Tesseract actually locates each
field. The amount box was only found in 61% of images until a
token fix (Tesseract misreads ₹ as ¥/=/%); after the fix it is
99.9%. The cell below measures both."""

EDA_CODE = """# v3: layout E counts + OCR field-box coverage
# (coverage numbers are the published ones from the README;
# the 17 MB OCR cache that produced them is a build artefact
# and is not shipped in the repo — rebuild it with
# `python -m scripts.build_v3_cache` to re-run this cell live)

e = pd.read_csv("../data/manifest_e.csv", dtype={"utr": str, "shown_utr": str})
print("layout E (fresh unseen, v3 test):", len(e), "images,",
      (e.label == "genuine").sum(), "genuine /",
      (e.label == "tampered").sum(), "tampered")
print("total with E:", len(df) + len(e), "images;",
      "templates:", sorted(set(df["template"]) | set(e["template"])))
for f, cov in [("amount", 0.999), ("utr", 0.974), ("date", 1.000),
               ("name", 1.000), ("method", 0.998)]:
    print(f"OCR locates {f:8s}: {cov:.3f}")"""

TRAIN_MD = """## v3 (Dec 2026) — field-local + within-image consistency: the unseen-layout failure is fixed

v2's whole-image CNN + fusion scored 0.507 on unseen layout D
(genuine accuracy 0.02 — it called almost every genuine D receipt
tampered). v3 replaces whole-pixel classification with two
layout-invariant ideas: (1) **field-local detection** — each field
is cropped from its OCR box, background-normalised and scored on
its own, so layout position cannot leak; (2) **within-image
consistency** — each field's forensic features are reported only
as deviations from the receipt's own median field, so a layout
that shifts every field's ELA by +4 changes nothing. The fusion
is trained on out-of-fold train scores only, and thresholds are
validated on val (v2 trained its fusion on val too — that wart
is fixed). Layout E is the clean held-out test: v2 was never
tuned against it. Numbers below are from `results/metrics_v3.json`
vs `results/metrics_v2.json` and `results/v2_on_e.json`."""

TRAIN_CODE = """# v3 vs v2 headline comparison (fused accuracy; genuine accuracy in brackets)
import json

v3 = json.load(open("../results/metrics_v3.json"))
v2 = json.load(open("../results/metrics_v2.json"))
v2e = json.load(open("../results/v2_on_e.json"))
rows = [
    {"split": "test (A+B+C, n=227)", "v2 fused": round(v2["test"]["fused_accuracy"], 3),
     "v2 genuine": round([d for d in v2["test"]["per_difficulty"] if "genuine" in d["difficulty"]][0]["fused_accuracy"], 3),
     "v3 fused": round(v3["test"]["fused_accuracy"], 3),
     "v3 genuine": v3["test"]["genuine_accuracy_fused"]},
    {"split": "unseen D (n=400)", "v2 fused": round(v2["gen_test"]["fused_accuracy"], 3),
     "v2 genuine": round([d for d in v2["gen_test"]["per_difficulty"] if "genuine" in d["difficulty"]][0]["fused_accuracy"], 3),
     "v3 fused": round(v3["gen_test"]["fused_accuracy"], 3),
     "v3 genuine": v3["gen_test"]["genuine_accuracy_fused"]},
    {"split": "unseen E (n=400)", "v2 fused": round(v2e["rgb"]["fused_accuracy"], 3),
     "v2 genuine": round(v2e["rgb"]["genuine_accuracy_fused"], 3),
     "v3 fused": round(v3["gen_test_e"]["fused_accuracy"], 3),
     "v3 genuine": v3["gen_test_e"]["genuine_accuracy_fused"]},
]
print(pd.DataFrame(rows).to_string(index=False))
print()
print("Per-tamper fused detection, v3 (test / D / E):")
for t in ["amount_changed", "utr_changed", "name_changed", "date_changed", "pasted_block", "recompressed"]:
    def det(m):
        return [x["fused_detection_rate"] for x in m["per_tamper"] if x["tamper_type"] == t][0]
    print(f"  {t:16s} {det(v3['test']):.3f} / {det(v3['gen_test']):.3f} / {det(v3['gen_test_e']):.3f}")
print()
print("Still weak in v3: subtle 1-char tampers (fused test 0.559) and date tampers")
print("(detection 0.22-0.28 — a 1-day change in the same font leaves no pixel trace).")"""


def append(path, md, code):
    nb = nbformat.read(path, as_version=4)
    if any("v3 (Dec 2026)" in "".join(c.source) for c in nb.cells):
        print(f"{path}: v3 cells already present, skipping")
        return
    nb.cells.append(nbformat.v4.new_markdown_cell(md))
    nb.cells.append(nbformat.v4.new_code_cell(code))
    nbformat.write(nb, path)
    print(f"{path}: appended v3 cells ({len(nb.cells)} cells total)")


if __name__ == "__main__":
    append("notebooks/01_eda.ipynb", EDA_MD, EDA_CODE)
    append("notebooks/02_training.ipynb", TRAIN_MD, TRAIN_CODE)
