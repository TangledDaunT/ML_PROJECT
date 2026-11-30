"""Optional local image-prediction API for exported Colab models."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from shared.features import extract_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = ROOT / "artifacts" / "models"
LABEL_MAPPING = ROOT / "artifacts" / "label_mapping.json"
MODEL_FILES = {
    "SVM": "svm.joblib",
    "Random Forest": "random_forest.joblib",
    "KNN": "knn.joblib",
    "Decision Tree": "decision_tree.joblib",
}

app = FastAPI(title="Crop Pest Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def load_available_models() -> tuple[dict, list[str]]:
    if not LABEL_MAPPING.is_file():
        return {}, []
    mapping = json.loads(LABEL_MAPPING.read_text(encoding="utf-8"))
    classes = mapping.get("classes", [])
    if not classes:
        return {}, []
    models = {
        name: joblib.load(MODEL_DIRECTORY / filename)
        for name, filename in MODEL_FILES.items()
        if (MODEL_DIRECTORY / filename).is_file()
    }
    return models, classes


@app.get("/health")
def health() -> dict:
    try:
        models, _ = load_available_models()
    except (OSError, ValueError, EOFError) as error:
        raise HTTPException(status_code=500, detail=f"Could not load model artifacts: {error}") from error
    return {
        "prediction_available": bool(models),
        "models": list(models),
        "detail": "Ready" if models else "No trained model artifacts found.",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str = Form("SVM")) -> dict:
    try:
        models, classes = load_available_models()
    except (OSError, ValueError, EOFError) as error:
        raise HTTPException(status_code=500, detail=f"Could not load model artifacts: {error}") from error
    if not models:
        raise HTTPException(
            status_code=503,
            detail="Prediction requires exported model artifacts and label_mapping.json.",
        )
    if model not in models:
        raise HTTPException(status_code=400, detail=f"Model is unavailable: {model}")

    content = await file.read()
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.")
    try:
        vector = extract_features(image).reshape(1, -1)
        classifier = models[model]
        category = str(classifier.predict(vector)[0])
        probabilities = classifier.predict_proba(vector)[0]
        confidence = float(np.max(probabilities))
    except (ValueError, cv2.error, AttributeError) as error:
        raise HTTPException(status_code=422, detail=f"Could not classify this image: {error}") from error
    if category not in classes:
        raise HTTPException(status_code=500, detail="Model prediction is missing from label mapping.")
    return {"category": category, "confidence": confidence, "model": model}
