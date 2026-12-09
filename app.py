import os
os.environ["HF_HOME"] = "/tmp"
os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache"
os.environ["XET_CACHE"] = "/tmp/xet_cache"
from huggingface_hub import hf_hub_download
import io
import time
import re
import numpy as np
import onnxruntime as ort

from PIL import Image, UnidentifiedImageError
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Form

MODEL_PATH = hf_hub_download(
    repo_id="Bilalqau/lab8-chest-xray-resnet18",
    filename="best_model.onnx",
    cache_dir="/tmp/huggingface"
)
image_model = None
MAX_BYTES = 5 * 1024 * 1024


def load_image_model():
    return ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global image_model
    image_model = load_image_model()
    print("ONNX ResNet18 model loaded successfully!")
    yield
    image_model = None


app = FastAPI(
    title="Chest X-Ray Analysis API",
    description="Educational image classification service",
    version="1.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": image_model is not None,
        "model": "ResNet18 ONNX",
        "classes": ["Normal", "Pneumonia"]
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are supported"
        )

    contents = await file.read()

    if len(contents) > MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 5 MB limit"
        )

    try:
        image = Image.open(io.BytesIO(contents)).convert("L")
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image"
        )

    if image_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    start_time = time.perf_counter()

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    input_array = array[np.newaxis, np.newaxis, :, :]

    output = image_model.run(
        ["output"],
        {"input": input_array}
    )[0]

    logit = float(output[0][0])
    p_pneumonia = 1.0 / (1.0 + np.exp(-logit))

    latency_ms = (time.perf_counter() - start_time) * 1000

    prediction = (
        "Pneumonia" if p_pneumonia >= 0.5 else "Normal"
    )

    return {
        "prediction": prediction,
        "probabilities": {
            "Normal": round(1 - p_pneumonia, 6),
            "Pneumonia": round(p_pneumonia, 6)
        },
        "latency_ms": round(latency_ms, 2)
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    note: str = Form("")
):
    image_result = await predict(file)

    safe_note = re.sub(
        r'\b[\w.+-]+@[\w.-]+\.\w+\b',
        '[EMAIL REDACTED]',
        note
    )

    safe_note = re.sub(
        r'\b\+?\d[\d\s()-]{7,}\b',
        '[PHONE REDACTED]',
        safe_note
    )

    return {
        "image_analysis": image_result,
        "text_analysis": {
            "note_received": bool(note.strip()),
            "masked_note": safe_note,
            "classifier_available": False,
            "status": "No validated medical text classifier available"
        },
        "overall_status": "Image analysis completed"
    }
