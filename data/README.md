# UPI Shield — data

## What is in here
There is deliberately **no real payment data** in this project.
`data/raw/` (gitignored, ~119 MB, 2,600 images) is generated locally
by `src/generate_data.py` — every receipt is drawn from scratch with
PIL in one of three generic layouts (A, B, C). No real names, phone
numbers, bank accounts or UTRs exist anywhere in the data; all values
are randomly generated fakes (seed 42).

## Layouts
- **A** — centred layout, green accent (trained on)
- **B** — left-aligned layout, teal accent, dark header (trained on)
- **C** — payee-first layout, blue accent, bordered card — **never**
  in train/val; it is the unseen-layout generalisation test

## Labels
- `label`: genuine / tampered
- `tamper_type`: none, amount_changed, utr_changed, name_changed,
  date_changed, pasted_block, recompressed
- `difficulty`: none / easy / subtle / hard (how visible the edit is)
- `split`: train / val / test / gen_test
- `shown_*`: the values actually visible in the image — for an amount
  tamper, `shown_amount` is the edited figure while `amount_words`
  still says the old amount. This is what OCR would read, and it is
  what the rule checks use (a perfect-OCR proxy; real OCR accuracy
  is measured separately when Tesseract is installed).

## Hard negatives
200 genuine images are JPEG re-compressed (q50–70) but keep the
genuine label, so the model cannot learn the shortcut
"compressed = fake".

## Regenerate
```bash
python -m src.generate_data   # ~1 minute, seed 42, deterministic
```
`data/manifest.csv` (committed) is the full index: filename, split,
label, tamper type, difficulty, template, true values and shown values.
