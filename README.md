# UPI Shield — Fake UPI Receipt Detector

**One line:** upload a UPI payment screenshot, and UPI Shield tells you whether it looks genuine or tampered — and *which* field was edited, *how subtly*, and *where* the model got suspicious.

A fake UPI payment screenshot is one of the most common small frauds in India: a seller delivers goods, the buyer shows a "Payment Successful" screenshot with the amount edited from ₹720 to ₹7,200, and the money never arrives. This project detects that kind of edit. It is a **synthetic-data proof of concept** — read the limitations before judging it.

## How it works (v3)

I don't trust any single signal on its own. In v3 I compare fields against each other instead of classifying whole-image pixels — in v1/v2 the whole-image CNN learned the layout, not the forgery, and scored 0.507 on an unseen layout. Four checks are fused:

| Check | What it catches | What it cannot do |
|---|---|---|
| **Field-local classifier** (per-field descriptors + random forest) | Each field (amount / UTR / date / payee / method row) is cropped from its OCR box, background-normalised to white and scored on its own — re-typed text in a different font, size or ink colour, and pasted blocks. Position cannot leak, so layout cannot be memorised | A 1-character change in the same font and ink is nearly invisible at field level too; a whole-image re-save has no single tampered field |
| **Within-image consistency** (per-field forensics as deviations from the receipt's own median field) | A tampered field differs from its sibling fields in the same receipt (ELA, noise, edge sharpness, ink colour) while genuine fields agree with each other. Absolute levels never enter the model, so a layout that shifts every field's ELA changes nothing | Same blind spot as above for subtle same-font edits; needs OCR to locate at least 2–3 fields |
| **Global forensic stats** (ELA + block / noise / DCT) | Whole-image re-compression — the one tamper with no single field | Weak on flat-colour graphics; shifts with re-saving |
| **OCR cross-check + rules** (Tesseract when installed) | Amount digits vs amount-in-words, UTR format, date/time plausibility — the things pixels cannot read | Depends on OCR accuracy (measured below); falls back to values the user types |

The checks are combined by a **stacking classifier** (random forest) into one fused score, with an **Uncertain band** in the middle: below 0.35 → Likely Genuine, above 0.65 → Likely Tampered, between → Uncertain, manual check. The fusion is trained on **out-of-fold train scores only** (field model 3-fold OOF, consistency RF 3-fold OOF); thresholds are validated on val, which the fusion never saw — fixing the v2 wart where the fusion trained on val too. The tamper *type* is named by evidence, not a classifier head: rule violations first (amount-vs-words mismatch → amount, future/invalid date → date, bad UTR → UTR), then the suspect field, then the global fallback (fusion confident but no field stands out → recompressed), then the consistency outlier field — see `src/naming.py`. Naming never returns "genuine" (a v2 wart, fixed).

## Architecture

```mermaid
flowchart LR
    IMG["Receipt image"] --> OCR["OCR - Tesseract<br/>locate + read fields"]
    OCR --> CROP["Field crops<br/>bg-normalised, unscaled<br/>on fixed canvas"]
    CROP --> FIELD["Field classifier<br/>RF over crop descriptors<br/>ink / shape / ELA / size"]
    IMG --> CONS["Per-field forensics<br/>as deviations from the<br/>receipt's own median"]
    CONS --> CONSRF["Consistency RF<br/>+ unsupervised outlier"]
    IMG --> ELA["Global forensic stats<br/>ELA / block / noise / DCT"]
    OCR --> RULES["Rule checks<br/>amount vs words, UTR format,<br/>date not in future"]
    FIELD --> FUSE["Random-forest fusion"]
    CONSRF --> FUSE
    ELA --> FUSE
    RULES --> FUSE
    FUSE --> VERDICT["Verdict + suspect-field<br/>highlight + ELA heatmap<br/>+ OCR table"]
    FIELD --> NAME["Evidence-based<br/>tamper naming"]
    RULES --> NAME
    CONSRF --> NAME
```

## The data (synthetic — deliberately)

There is **no public dataset of real vs fake UPI screenshots**, and there should not be: a real screenshot contains a person's name, bank account and UTR. So every image is generated with PIL in five **generic** layouts (no real app's logo, branding or screen copy):

- **Template A** — centred, green accent (trained on)
- **Template B** — left-aligned, teal accent, dark header (trained on)
- **Template C** — payee-first, blue accent, bordered card (trained on)
- **Template D** — amount-first, purple accent, cream background, amber rule, UTR last — **never trained on**; the v2 unseen-layout test (v2 was tuned against it, so it is no longer uncontaminated)
- **Template E** — amount-LAST, orange accent, blue-grey background, card before amount — **never trained on and never used to tune anything**; the v3 clean held-out test

**3,000 images, seeds 42 (A–D) and 123 (E):** 1,200 genuine (incl. 200 re-compressed genuine *hard negatives*, so the model cannot learn "compressed = fake") + 1,200 tampered in A/B/C, plus 200 genuine / 200 tampered in each of D and E. Splits: train 1,746 / val 227 / test 227 / gen_test (D) 400 / gen_test_e (E) 400.

Every image is randomised per-image (element positions ±5 px, row spacing, background/card shades, row-order swaps) so no field sits at a fixed pixel position, and train-split images get one random augmentation (JPEG q30–95 / small crop / brightness-contrast jitter). Subtle 1-character tampers are oversampled: 70% of tampers. Receipt dates are always in the past 365 days.

Tamper types: `amount_changed`, `utr_changed`, `name_changed`, `date_changed`, `pasted_block`, `recompressed`. Difficulty: `easy` (different font, bigger, colour shift) / `subtle` (exactly one character changed, same font; two subtle renderings: exact, or 1 px shift with a near-identical colour) / `hard` (same font, 1 px size difference, then re-compressed to blend seams). The amount tamper never updates the words line — that is what the OCR check catches.

`data/manifest.csv` (+ `data/manifest_e.csv` for layout E) is the full index (true values + the values actually shown in the image). Regenerate everything with `python -m src.generate_data` (+ `python -m src.generate_layout_e` for E). The pilot dataset zip is at `~/workspace/upishield-pilot-dataset.zip` (3,000 images + manifests).

## What changed in v3 (Dec 2026 — the field-comparison fix)

v2's headline failure was fused accuracy **0.507** on unseen layout D, genuine accuracy **0.02**. Two rounds of augmentation and extra layouts could not fix a model that keys on layout, so in v3 I changed the representation instead of the augmentation:

1. **Field-local detection.** Fields are located with OCR word boxes — the same boxes available at inference, never the generator's boxes. Each field is cropped separately, its background normalised to white (local background colour subtracted), and placed *unscaled* on a fixed 256×64 canvas (RGB grey + ELA grey), so layout position cannot leak but absolute font size and ink colour survive. A classifier scores each field crop; the receipt score is the max field score and the named field is the argmax. Field-level AUC: train OOF 0.836, val 0.897, test 0.876, **D 0.836, E 0.810** — the field signal generalises across layouts, unlike the whole-image CNN. Per field: name 1.000, method 0.98–1.00, amount 0.60–0.82, UTR 0.59–0.64, date 0.59–0.82.
2. **Within-image consistency.** Every per-field forensic feature (ELA mean/std/p95, noise, edge sharpness, ink colour/fraction, box size) is reported only as a deviation from the receipt's own median field (and, for the four 14 px card rows, from the row median). Absolute levels never enter the model — a layout that shifts every field's ELA by +4 changes nothing (unit-tested: a global ELA shift leaves the consistency vector identical). Two scorers: an unsupervised outlier score (max field mean |z| vs train-genuine scales; AUC 0.63–0.67) and a random forest over the deviation vector (AUC 0.70–0.74). Consistency alone gets **genuine accuracy 0.95–1.00 on unseen layouts** (v2: 0.02 on D) and names the field correctly 0.48–0.52 of the time — but detects only ~25% of tampers on its own, because subtle tampers leave no pixel trace.
3. **A descriptor field model instead of a field CNN.** A small Keras CNN on the field crops was tried first and stopped: it could not finish one fold in ~15 CPU-minutes on this VM (1.5 shared CPUs, TF without AVX512). The shipped field classifier is a random forest over ~70 cheap crop descriptors (ink colour/amount, row/col ink profiles, 4×8 ink grid, ELA inside vs outside ink, edge strength, ink bounding box) + field one-hot. Same crops, same contract, trains in 30 seconds.
4. **Fusion trained honestly.** Out-of-fold train scores only; thresholds validated on val (uncertain rate on val 18.9%, decided accuracy 0.837). v2 trained its fusion on OOF train *plus val*, so val could not validate anything.
5. **Two naming fixes.** (a) Naming never returns "genuine" — in v2 the head fallback could name a tampered receipt "genuine" while the verdict said Tampered. (b) The amount-vs-words rule is gated on the *words* confidence only, not the amount token's: measured on 3,000 images, Tesseract's confidence on the amount token is <60 in 85% of images (mean 30.0 — the ₹ glyph wrecks it), so the old gate blocked the rule 85% of the time even when the amount value was read correctly. Words confidence is reliable (mean 93.6, never <60). This one fix moved tamper naming from 0.48 to 0.57 on test and 0.50 to 0.63 on E. (c) A global fallback: fusion confident but no field stands out → `recompressed` (previously named 0% correctly).
6. **OCR amount-box fix.** Tesseract misreads ₹ as ¥/=/%/* in `image_to_data`, so the amount field box was located in only 61% of images. The field locator now strips leading non-digits from the token (and accepts comma-dropped amounts) — coverage is now 0.999 for amount, 0.974 UTR, 1.000 date, 1.000 name, 0.998 method.
7. **App:** the Grad-CAM view is replaced by a suspect-field highlight (a red box on the exact field flagged) plus a per-field score table; batch mode now runs the full v3 pipeline per receipt. The v2 Keras model and its training/evaluation scripts are kept in the repo for comparison; `src/predict.py` now serves v3 (no TensorFlow needed at inference).

I checked v3 against v2 on the same splits. Unseen-layout accuracy went from 0.507 to **0.807 (D)** and **0.770 (E)**, and genuine accuracy from 0.02 to **0.92 (D) / 0.91 (E)**. Seen-test accuracy went from 0.722 to 0.815. Tamper naming went from 0.38 / 0.42 to 0.57 / 0.60 / 0.63 (test / D / E), and subtle-tamper detection from 0.37 to 0.56–0.61. The model also answers more often now: only 11–13% of receipts land in Uncertain (v2: 39% test, 59% D), at 0.81–0.85 decided accuracy. JPEG robustness got a lot better (q90 fused 0.744 vs v2's 0.564). One thing got worse: centre-crop robustness fell to 0.612 from 0.700 — cropping shifts the OCR boxes the fields depend on.

## What changed in v3.1 (Dec 2026 — the real-GPay guard)

v3 was tested on a **real** receipt for the first time: a genuine dark-mode Google Pay screenshot (₹40, UTR ending …6791). The app called it **"Likely Tampered" at fused 0.85 — wrong**. Measured causes, not guesses:

1. **OCR located only 1 of 5 fields on the primary pass** (the UTR). The amount ("₹40", no paise, huge glyphs) produced no word at all under the default page segmentation; the date "27 Nov 2026," failed the field locator because of the trailing comma; the payee name failed because the locator only knew the "Paid to X" form, not "To X".
2. **The consistency score was degenerate with one field**: it compares a field against the receipt's own median, so a single field compared against itself returned 1.777 and drove the fusion to Tampered. The field classifier itself was right on the one field it saw (UTR 0.013 = genuine).
3. **The naming fallback was meaningless**: with no field standing out it named the receipt "recompressed" — no evidence for that at all.

Fixes (all in `src/predict.py`, `src/ocr.py`, `src/naming.py`, `src/field_features.py`):

- **Consistency gate.** With fewer than 3 fields located, the consistency RF and unsupervised scores are forced to 0 (neutral) and reported as `consistency_disabled`. `unsupervised_outlier` also returns 0.0 with <2 fields — there is nothing to compare a field against.
- **Layout guard.** Judged on the *primary* OCR pass only: if it locates <3 fields, or no amount, the verdict is forced to **Uncertain — manual check**, the displayed fused score is neutralised to 0.50 (the raw score is kept as `fused_score_raw`), the tamper name is "unknown" (`guard:insufficient-evidence`), and the app shows an explicit banner explaining why. The guard never fires on the synthetic layouts (primary pass locates 4–5 fields including the amount), so the v3 numbers below are unchanged — re-running `scripts/evaluate_v3` after the fix reproduces them exactly.
- **Dark-mode OCR (tried, honestly partial).** Tesseract reads dark text fine — the inverted pass returns the *identical* 48 words, so inversion alone adds nothing. What helped: a second-chance sparse-text (PSM 11) pass on dark images where no amount was found, which recovers the big display amount ("40", box 148×72 px), plus locator fixes (date year with trailing punctuation, "To <Name>" payee form, large bare-integer display amounts). On the real receipt this raised located fields from 1 to 4 and read the amount, date and name correctly — but the amount came from the *second-chance* pass, not the primary one, so the guard still (correctly) fires: the layout is not recognised, even though more text is now read. The guard, not the OCR recovery, is the fix.
- **Naming fix.** The `recompressed` fallback only fires when ≥3 fields were found; with fewer, the name is "unknown" / `insufficient-evidence`.
- **A merge bug found by this work.** The word-box merge computed overlap as `(min−max) × (min−max)` without clamping, so two boxes missing in *both* dimensions gave negative × negative = positive "overlap" and every word falsely matched an unrelated one, scrambling the word list (and with it the date, which read "27 Nov 6331"). Fixed with per-dimension clamping; regression-tested in `tests/test_v3_guard.py` (46 tests total, was 38).

After the fix the same real receipt returns **Uncertain — manual check** with the guard banner, raw fused score 0.78 shown for transparency, tamper type "unknown". That is the correct answer for an image the model was never trained to judge: the model now says "I don't know" instead of accusing a genuine payment. The synthetic demo samples are unchanged (genuine D → Likely Genuine 0.28, amount tampered → Likely Tampered 0.99, pasted → Likely Tampered 0.97).

## Results

> All numbers below are real, from `scripts/evaluate_v3.py` on the held-out splits (v2 numbers from `results/metrics_v2.json` and `results/v2_on_e.json`). Nothing here is a claim about real-world fraud detection.
>
> One honesty note on method: the fusion model's rule features are computed from the manifest's `shown_*` values — the text actually visible in the image, i.e. a perfect-OCR proxy — except the naming numbers, which use real OCR (one Tesseract pass per image, cached during the build; the 17 MB cache file is a build artefact and is not shipped in the repo). The OCR accuracy table below (98%+ on clean renders, exact-value match) is what justifies that proxy; on noisy real photos the rules would be less reliable.

### Headline

| Split | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE |
|---|---|---|---|---|---|---|---|
| test, A+B+C (n=227) | Field-max alone | 0.700 | — | — | — | 0.762 | — |
| test, A+B+C (n=227) | Consistency RF alone | 0.670 | — | — | — | 0.730 | — |
| test, A+B+C (n=227) | **Fused v3** | **0.815** | 0.933 | 0.654 | 0.769 | 0.858 | 0.032 |
| test, A+B+C (n=227) | Fused v2 (for comparison) | 0.722 | 0.833 | 0.514 | 0.636 | 0.766 | 0.029 |
| gen_test, unseen D (n=400) | Field-max alone | 0.652 | — | — | — | 0.686 | — |
| gen_test, unseen D (n=400) | Consistency RF alone | 0.665 | — | — | — | 0.738 | — |
| gen_test, unseen D (n=400) | **Fused v3** | **0.807** | 0.897 | 0.695 | 0.783 | 0.852 | 0.089 |
| gen_test, unseen D (n=400) | Fused v2 (for comparison) | 0.507 | 0.504 | 0.995 | 0.669 | 0.728 | 0.157 |
| gen_test_e, unseen E (n=400) | **Fused v3** | **0.770** | 0.870 | 0.635 | 0.734 | 0.831 | 0.062 |
| gen_test_e, unseen E (n=400) | Fused v2 RGB / ELA | 0.662 / 0.593 | — | — | — | 0.727 / 0.685 | 0.084 / 0.091 |

v2 was scored on E after the fact (`results/v2_on_e.json`): on E it does much better than on D (RGB fused 0.662, genuine 0.695) — the D failure does not replicate identically on every new layout, which is itself a finding: unseen-layout performance varies by layout (D 0.51, E 0.59–0.66). v3 beats v2 on both unseen layouts and on the seen test.

### Per-tamper-type detection (fused) and naming

| Tamper type | test detection / named | D detection / named | E detection / named |
|---|---|---|---|
| amount_changed | 1.000 / 0.952 | 1.000 / 1.000 | 1.000 / 1.000 |
| utr_changed | 0.368 / 0.368 | 0.333 / 0.278 | 0.306 / 0.444 |
| name_changed | 1.000 / 0.947 | 1.000 / 1.000 | 1.000 / 0.917 |
| date_changed | 0.278 / 0.167 | 0.281 / 0.188 | 0.219 / 0.250 |
| pasted_block | 0.933 / 0.600 | 0.821 / 0.357 | 0.643 / 0.464 |
| recompressed | 0.267 / 0.267 | 0.679 / 0.643 | 0.536 / 0.536 |

Overall tamper-type exact accuracy: **test 0.570, D 0.600, E 0.625** (v2: test 0.383, D 0.420). Amount detection is 1.000 everywhere because the amount-vs-words rule fires even when the pixels show nothing; name detection is 1.000 everywhere because a re-typed name changes ink colour/font against its sibling fields. Date is still the weakest type: a 1-day change in the same font leaves almost no trace anywhere.

### Per-difficulty accuracy (fused)

| Difficulty | test | D | E |
|---|---|---|---|
| easy (different font/size) | 0.857 | 0.884 | 0.925 |
| subtle (exactly 1 character changed) | 0.559 | 0.606 | 0.561 |
| hard (same font, re-compressed to blend) | 0.778 | 0.840 | 0.583 |
| none (genuine) | 0.958 | 0.920 | 0.905 |

Subtle tampers improved on the seen test (v2 fused 0.368 → 0.559) and are now honestly ~0.56–0.61 everywhere instead of v2's 0.99-on-D artefact (v2 "caught" D subtle tampers only by calling everything tampered). A single changed digit in the same font is still the honest weak spot.

### The unseen-layout tests — the headline failure, fixed

On D (400 images) the fused v3 model scores **0.807 accuracy** with genuine accuracy **0.920**; on E (400 images, never used for any tuning decision) **0.770** with genuine accuracy **0.905**. Verdict breakdown: D — 219 "Likely Genuine", 129 "Likely Tampered", 52 "Uncertain" (decided accuracy 0.839); E — 224 / 125 / 51 (decided accuracy 0.814). Calibration on unseen layouts is reasonable (ECE 0.089 D, 0.062 E vs v2's 0.157 / 0.084–0.091). The failure mode that defined v1 and v2 — genuine receipts on a new layout flagged as tampered — is gone: the field-max score alone gets 1.000 genuine accuracy on test and D, 0.990 on E, because a genuine field never looks different from its siblings.

### Robustness (test n=227)

| Condition | Field-max | Fused v3 | Fused v2 |
|---|---|---|---|
| clean | 0.700 | 0.815 | 0.722 |
| JPEG re-save q90 | 0.665 | 0.744 | 0.564 |
| JPEG re-save q70 | 0.670 | 0.762 | 0.586 |
| JPEG re-save q50 | 0.674 | 0.767 | 0.621 |
| JPEG re-save q30 | 0.661 | 0.696 | 0.586 |
| centre-crop 95% | 0.630 | 0.612 | 0.700 |

v3 is far less JPEG-sensitive than v2 (the ELA-augmented v2 model collapsed at q90 because its ELA input changes on re-save; v3's field descriptors degrade gracefully). The one regression is centre-crop: 0.612 vs v2's 0.700 — cropping shifts the OCR boxes the field crops depend on, so the field scores degrade. That is a real weakness of the OCR-box design, reported here, not hidden.

### OCR (Tesseract 5.3.4, exact-value match on all 3,000 cached OCR passes)

| Field | Accuracy |
|---|---|
| UTR (12 digits) | 0.992 |
| Amount (exact value) | 0.982 |
| Date | 0.996 |

This is stricter than v2's substring-based check (which reported amount 1.000). The 1.7% amount errors are mostly Tesseract reading the ₹ glyph as a leading "7" (e.g. "74,932.25" for ₹4,932.25), which can false-fire the amount-vs-words rule on ~1.7% of genuine receipts. On real photos (glare, blur, cropping) OCR would be worse — that number is for clean renders only. Note: Tesseract lives outside the venv; it had to be reinstalled from the apt cache during the v3 build (the VM had lost it) — on a fresh machine install `tesseract-ocr` (see Run it).

### Calibration and the Uncertain band

Fused ECE on test is 0.032. Of 227 test receipts, 25 (11%) fall in the Uncertain band; on the decided 202, accuracy is 0.847. On the unseen layouts, 52–51 of 400 (13%) are Uncertain — v3 is decisive where v2 was mostly uncertain (59% on D). Thresholds (0.35 / 0.65) are carried over from v1/v2 and validated on val (uncertain rate 18.9%, decided accuracy 0.837), never tuned on test. One caveat: the unsupervised consistency score's train-chosen threshold does not transfer (accuracy 0.47–0.50 at that threshold despite AUC 0.63–0.67), so it is used only as a fusion feature, never as a standalone verdict.

### Why this architecture — the failed attempts before it

I tried the bigger models first and they all failed the same way. A CNN trained from scratch sat at chance for 9 epochs (see `src/model.py`). The frozen MobileNetV2 + heads in v1/v2 learned the layouts I trained on but scored 0.507–0.520 on unseen ones, and two fix rounds — randomisation, augmentation, ELA inputs, extra layouts E/F — did not move that number at all. For v3 I tried a field-crop CNN and stopped it after about 15 CPU-minutes: it could not finish one fold on this machine. So the shipped v3 model is deliberately boring: per-field descriptors + a random forest, and per-field forensics measured against the receipt's own median. What fixed generalisation was changing the representation, not a bigger model — the per-field AUCs (0.81–0.88 on all five layouts) are the proof.

## Threat model — what it catches, what it does not

**Catches (in this synthetic setting):** re-typed amounts/UTRs/names/dates in a different font, size or ink colour; copy-pasted blocks with a mismatched background; whole-image double compression; the classic amount-vs-words mismatch; name changes (detection 1.000 on all splits).

**Does not catch:** a subtle 1-character change in the same font and ink (detection ~0.56, date ~0.22–0.28); a fake receipt **re-rendered from scratch** in one consistent pass (there is no edit seam to find); a professionally edited screenshot where every field, including the words line, was changed consistently; a screenshot of a *real* payment that was never made (the receipt is real, the payment is not — no image method can detect that); a receipt that has been centre-cropped (accuracy drops to 0.61); any receipt where OCR cannot locate the fields (the field scores degrade to 0 and only forensic + rules remain). **Real app screenshots in dark mode or unfamiliar layouts are not judged at all:** if the primary OCR pass locates fewer than 3 fields or no amount, the v3.1 layout guard forces Uncertain with an explicit banner instead of a verdict (measured on a real dark-mode Google Pay receipt: before the guard it was wrongly called "Likely Tampered" at 0.85; after it, Uncertain).

**Ethics:** this tool must never be used to accuse a real person of fraud on its own. A bank statement / UTR verification with the bank is the only real check. The app carries this warning on every screen.

## Honest limitations

1. **Synthetic only.** Flat PIL graphics, five layouts, four fonts. Real screenshots have camera noise, screen glare, cropping, dark mode, and dozens of app layouts. The unseen-layout tests measure exactly this gap — and v3 closes it on two synthetic layouts (0.81 / 0.77), which is evidence about the *method*, not a claim about real screenshots.
2. **Subtle tampers are still mostly missed.** One changed digit in the same font: fused 0.56–0.61. A careful forger who changes one digit and nothing else will usually pass — unless it is the amount (the words line catches it) or the name (ink/font gives it away).
3. **Date tampers are the weakest type.** Detection 0.22–0.28, naming 0.17–0.25. A 1-day date change in the same font is nearly invisible to every signal in this pipeline.
4. **OCR is a single point of failure.** Field crops, consistency features and the rule checks all depend on Tesseract locating the fields. If OCR fails (blur, glare, unusual fonts), the field scores fall back to 0 and only global forensic + rules remain. Centre-crop robustness (0.612) measures this directly.
5. **The unsupervised consistency threshold does not transfer.** Its AUC is 0.63–0.67, but the train-chosen threshold gives ~0.47–0.50 accuracy on every split — it is a ranking feature for the fusion, not a verdict on its own.
6. **Small pilot, and run-to-run variance is real.** 3,000 images; the field model trains in 30 seconds and the fusion in seconds. Per-type numbers (especially date naming) move between runs — treat them as indicative, not exact.
7. **No 100% claims.** The Uncertain band exists because a detector that is always sure is a detector that is sometimes confidently wrong — v3 is decisive more often than v2, but it is still wrong about ~1 in 5 receipts overall and ~1 in 2 subtle tampers.
8. **Real screenshots are out of scope — measured, not assumed.** The one real receipt ever run through the app (a genuine dark-mode Google Pay screenshot, Dec 2026) was wrongly called "Likely Tampered" at fused 0.85 before v3.1: the primary OCR pass located only 1 of 5 fields, the consistency score degenerated on a single field (1.777), and the naming fallback invented "recompressed". v3.1 adds a layout guard that forces Uncertain on unrecognised layouts instead of a verdict, and dark-mode OCR recovery (second-chance sparse-text pass + locator fixes) that raised located fields on that receipt from 1 to 4 — but the guard still fires, because the layout is not recognised. The synthetic numbers in this README (0.81 D / 0.77 E) are evidence about the *method* on synthetic layouts only; they say nothing about real app screenshots, and the app must not be quoted as working on them.

## Run it

```bash
# 0. OCR (needed for the field boxes / rule checks / naming; Tesseract 5.3.4)
sudo apt-get install -y tesseract-ocr   # or: dpkg -i from the apt cache
# 1. Data (regenerates 2,600 images + 400 layout-E images, ~1 min)
python -m src.generate_data
python -m src.generate_layout_e
# 2. OCR cache: one Tesseract pass per image (~35 min single-threaded
#    on this VM; resumes safely, and it is what every v3 step reads)
python -m scripts.build_v3_cache
# 3. Field model (descriptors + random forest, ~1 min) + v3 evaluation
python -m scripts.train_field_model
python -m scripts.evaluate_v3
# 4. App
streamlit run app/app.py
# 5. API
uvicorn app.api:app --port 8000
# 6. Tests (46 unit tests: rules + ELA/forensics + v2 fix + v3 field
#    + v3.1 guard)
python -m unittest discover -s tests -v
```

Or `make data train evaluate test app`. The v2 pipeline is kept for comparison: `python -m src.train` (CNN heads + fusion, ~5 min CPU) and `python -m src.evaluate` (v2 numbers), plus `python -m scripts.v2_on_e` (v2 models on layout E). The build reuses a TensorFlow 2.22 / Streamlit 1.68 venv; on a fresh machine create one from `requirements.txt`. Note: Tesseract lives outside the venv (it is a system package) — if it disappears (e.g. after a VM rebuild) the app falls back to manual entry and the naming evaluation falls back to the classifier head; reinstall it and re-run evaluation.

## Project structure

```
UPI-Shield/
├── src/
│   ├── generate_data.py   # synthetic receipt generator (layouts A-D)
│   ├── generate_layout_e.py # layout E: fresh unseen test set (v3)
│   ├── config.py          # paths, splits, thresholds, v3 artefact paths
│   ├── model.py           # v2: frozen MobileNetV2 + 3 heads; ELA variant
│   ├── train.py           # v2: CNN training (RGB + ELA) + OOF fusion
│   ├── evaluate.py        # v2: test + gen_test + robustness + naming
│   ├── field_features.py  # v3: field crops, descriptors, consistency
│   ├── predict.py         # v3: field + consistency + fusion -> verdict
│   ├── naming.py          # evidence-based tamper naming (v2 head + v3)
│   ├── gradcam.py         # v2: where the whole-image model looked
│   ├── features_ela.py    # Error Level Analysis
│   ├── forensics.py       # block / noise / DCT stats
│   ├── ocr.py             # Tesseract wrapper (honest fallback)
│   └── rules.py           # UTR / amount / words / date checks
├── scripts/
│   ├── build_v3_cache.py  # one OCR pass per image -> results/v3_cache.json
│   ├── patch_cache_field_boxes.py  # recompute field boxes (no OCR re-run)
│   ├── train_field_model.py  # v3 field classifier (descriptors + RF)
│   ├── train_field_cnn.py    # v3 field CNN — tried, stopped (CPU)
│   ├── exp_consistency.py    # v3 experiment A: consistency alone
│   ├── evaluate_v3.py        # v3 full evaluation + robustness
│   ├── v2_on_e.py            # v2 baseline on layout E
│   └── update_notebooks_v3.py
├── app/
│   ├── app.py             # Streamlit: single + batch, suspect-field highlight
│   └── api.py             # FastAPI /predict (v3)
├── notebooks/
│   ├── 01_eda.ipynb       # data: counts, examples, ELA, + v3 layout E / OCR coverage
│   └── 02_training.ipynb  # training: curves, confusion, calibration, + v3 comparison
├── docs/recruiter-qa.md
├── tests/                 # unittest: rules + ELA/forensics + v2 fix + v3 field
├── data/                  # manifest.csv + manifest_e.csv (raw/ is gitignored)
├── results/               # metrics.json (v3, shipped), metrics_v1/v2/v3.json,
│   │                      # v2_on_e.json, v3_consistency.json,
│   │                      # field_model_v3.joblib, fusion_v3.joblib,
│   │                      # v3_consistency.joblib, best_model.keras
│   │                      # (v2 Keras model, kept for comparison),
│   │                      # plots + per-tamper / per-difficulty CSVs.
│   │                      # Intermediate files (field crops, OCR cache,
│   │                      # round-2/round-3 metrics, temp weights) are
│   │                      # build artefacts and are not shipped — they
│   │                      # can be regenerated with the scripts above.
└── samples/               # 4 example receipts (incl. unseen layout D)
```
