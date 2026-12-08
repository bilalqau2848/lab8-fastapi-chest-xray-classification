from huggingface_hub import hf_hub_download
import os
import io
import time
import torch
import torch.nn as nn
import torchvision

from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException

MODEL_PATH = hf_hub_download(
    repo_id="Bilalqau/lab8-chest-xray-resnet18",
    filename="best_model.pth"
)

device = torch.device("cpu")
image_model = None
MAX_BYTES = 5 * 1024 * 1024

# IMPORTANT:
# Verify this preprocessing against your original Lab 6 code.
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


def load_image_model():

    model = torchvision.models.resnet18(weights=None)

    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    model.fc = nn.Linear(512, 1)

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model


@asynccontextmanager
async def lifespan(app: FastAPI):

    global image_model
    image_model = load_image_model()

    print("ResNet18 model loaded successfully!")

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
        "model": "ResNet18",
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
        image = Image.open(io.BytesIO(contents)).convert("RGB")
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

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = image_model(input_tensor)
        p_pneumonia = torch.sigmoid(output).item()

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


import re
from fastapi import Form


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    note: str = Form("")
):
    # Perform image classification
    image_result = await predict(file)

    # Mask email addresses and phone numbers in the note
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
