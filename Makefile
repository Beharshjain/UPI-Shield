VENV ?= ../CovidLens/.venv/bin/python
# (UPI Shield reuses the CovidLens venv on this machine — same
# TensorFlow 2.22 / Streamlit 1.68 stack. For a fresh machine:
#  python -m venv .venv && .venv/bin/pip install -r requirements.txt
# and set VENV=.venv/bin/python)

.PHONY: data data-e cache field-model evaluate-v3 train evaluate test app api samples

data:
	$(VENV) -m src.generate_data

# v3 (shipped): layout E, OCR cache, field model, v3 evaluation.
data-e:
	$(VENV) -m src.generate_layout_e

cache:
	$(VENV) -m scripts.build_v3_cache

field-model:
	$(VENV) -m scripts.train_field_model

evaluate-v3:
	$(VENV) -m scripts.evaluate_v3

# v2 (kept for comparison): CNN heads + fusion, v2 evaluation.
train:
	$(VENV) -m src.train

evaluate:
	$(VENV) -m src.evaluate

test:
	$(VENV) -m unittest discover -s tests -v

app:
	$(VENV) -m streamlit run app/app.py

api:
	$(VENV) -m uvicorn app.api:app --port 8000
