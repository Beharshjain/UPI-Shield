"""UPI Shield — small FastAPI service reusing src/predict.py (v3).

Endpoints:
  GET  /health   -> {"status": "ok", "model": true/false, ...}
  POST /predict  -> multipart image upload, returns the v3 verdict
                    dict (field scores + consistency + forensic +
                    rules + fused score), plus OCR fields when available.
                    Since v3.1 the dict also carries "layout_guard":
                    when the primary OCR pass locates <3 fields or no
                    amount, the verdict is forced to Uncertain and
                    the guard explains why — the raw fused score is
                    in "fused_score_raw" and must not be read as a
                    decision in that case.

Run from the repo root:
    uvicorn app.api:app --port 8000
"""
import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ocr import OCR_AVAILABLE  # noqa: E402
from src.predict import get_field_model, get_fusion, predict_image  # noqa: E402

app = FastAPI(title="UPI Shield API")


@app.on_event("startup")
def _load():
    get_field_model()
    get_fusion()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": get_field_model() is not None,
            "fusion_loaded": get_fusion() is not None,
            "ocr_available": OCR_AVAILABLE}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    result = predict_image(img)
    result["file"] = file.filename
    return result
