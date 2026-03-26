"""
Crop Disease Classifier - FastAPI Inference Server
----------------------------------------------------
Model: MobileNetV2-based transfer learning (4 classes: 0, 1, 2, 3)
Input: JPEG/PNG image from mobile app
Output: { "predicted_class": int, "confidence": float, "probabilities": [...] }

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000

EC2 checklist:
    - Open port 8000 in the EC2 security group (inbound TCP)
    - Install deps: pip install fastapi uvicorn[standard] tensorflow pillow numpy python-multipart
    - Place your artifacts/ folder next to this file
"""

import io
import json
import logging
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths  (adjust ARTIFACT_DIR if your folder is elsewhere)
# ---------------------------------------------------------------------------
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
MODEL_PATH   = ARTIFACT_DIR / "crop_classifier.keras"
META_PATH    = ARTIFACT_DIR / "metadata.json"

# ---------------------------------------------------------------------------
# Load model + metadata at startup (once, not per-request)
# ---------------------------------------------------------------------------
logger.info("Loading model from %s …", MODEL_PATH)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. "
        "Make sure the 'artifacts/' folder is in the same directory as main.py."
    )

model: tf.keras.Model = tf.keras.models.load_model(str(MODEL_PATH))
logger.info("Model loaded successfully.")

# Load metadata
with open(META_PATH) as f:
    metadata = json.load(f)

IMG_SIZE: tuple[int, int] = tuple(metadata["img_size"])          # (224, 224)
CLASS_LABELS: list[int]   = metadata["class_labels"]             # [0, 1, 2, 3]
NUM_CLASSES: int           = metadata["num_classes"]              # 4

logger.info("Metadata: img_size=%s  classes=%s", IMG_SIZE, CLASS_LABELS)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Crop Disease Classifier",
    description=(
        "Send a crop image (JPEG/PNG) and receive a disease class prediction "
        "(0–3) along with confidence scores."
    ),
    version="1.0.0",
)

# Allow requests from any origin (mobile app, browser, etc.)
# Tighten this in production by listing specific origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    predicted_class: int
    confidence: float                    # probability of the top class
    probabilities: dict[str, float]      # {"0": 0.12, "1": 0.75, ...}
    model_version: str = "1.0.0"


# ---------------------------------------------------------------------------
# Helper: preprocess an image exactly as done during training
# ---------------------------------------------------------------------------
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes → resize to IMG_SIZE → normalise to [0, 1]
    Returns shape (1, H, W, 3) ready for model.predict().
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}") from exc

    img = img.resize(IMG_SIZE, Image.BILINEAR)          # (224, 224)
    arr = np.array(img, dtype=np.float32) / 255.0       # normalise
    return np.expand_dims(arr, axis=0)                  # (1, 224, 224, 3)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def root():
    """Health check — returns model info."""
    return {
        "status": "ok",
        "model": "crop_classifier",
        "classes": CLASS_LABELS,
        "input_size": IMG_SIZE,
    }


@app.get("/health", tags=["Health"])
def health():
    """Simple liveness probe for load-balancers / monitoring."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(file: UploadFile = File(..., description="Crop image (JPEG or PNG)")):
    """
    Accepts a crop image and returns the predicted disease class (0–3).

    - **predicted_class**: integer label (0, 1, 2, or 3)
    - **confidence**: probability assigned to the top class
    - **probabilities**: softmax scores for all classes
    """
    # Validate MIME type
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Send JPEG or PNG.",
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file received.")

    # Preprocess
    input_tensor = preprocess_image(image_bytes)

    # Inference
    logger.info("Running inference on uploaded image (size=%d bytes)…", len(image_bytes))
    probs: np.ndarray = model.predict(input_tensor, verbose=0)[0]   # shape (4,)

    predicted_idx  = int(np.argmax(probs))
    predicted_class = CLASS_LABELS[predicted_idx]
    confidence      = float(probs[predicted_idx])

    probabilities = {str(CLASS_LABELS[i]): round(float(probs[i]), 6) for i in range(NUM_CLASSES)}

    logger.info("Prediction → class=%d  confidence=%.4f", predicted_class, confidence)

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
    )
