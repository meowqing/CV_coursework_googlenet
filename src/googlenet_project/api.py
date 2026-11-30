import os
import io
import base64
import zipfile
from html import escape
from contextlib import asynccontextmanager

import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from torchvision import transforms

from .model import GoogLeNet


MODEL = None
CLASSES = []
TRANSFORM = None
GALLERY_HTML = "<h1>Сначала загрузите ZIP через /predict</h1>"
EXPERIMENT = "reduced_2"
DEVICE = torch.device("cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, CLASSES, TRANSFORM, EXPERIMENT

    path = os.getenv(
        "MODEL_CHECKPOINT",
        "checkpoints/reduced_2/best_model.pt"
    )

    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    CLASSES = checkpoint["classes"]

    config = checkpoint["config"]
    model_config = config.get("model", config)
    experiment_config = model_config.get(
        "experiments", {}
    ).get(checkpoint.get("experiment", "reduced_2"), model_config)

    EXPERIMENT = checkpoint.get("experiment", "reduced_2")

    MODEL = GoogLeNet(
        num_classes=len(CLASSES),
        use_aux=model_config.get("use_aux", True),
        normalization=experiment_config.get("normalization", "batchnorm"),
        width_multiplier=experiment_config.get("width_multiplier", 0.5),
        extra_inception_blocks=experiment_config.get(
            "extra_inception_blocks", 0
        ),
        extra_inception_positions=experiment_config.get(
            "extra_inception_positions"
        )
    )

    MODEL.load_state_dict(checkpoint["model_state"])
    MODEL.to(DEVICE)
    MODEL.eval()

    TRANSFORM = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["mean"], checkpoint["std"])
    ])

    print(f"Model loaded: {EXPERIMENT}")

    yield

    MODEL = None


app = FastAPI(
    title="GoogLeNet Image Classification API",
    lifespan=lifespan
)


@app.get("/health")
def health():
    if MODEL is None:
        raise HTTPException(503, "Model is not ready")

    return {"status": "ready", "model": EXPERIMENT}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global GALLERY_HTML

    if MODEL is None:
        raise HTTPException(503, "Model is not ready")

    if not (file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "Please upload a ZIP archive")

    data = await file.read()

    if len(data) > 100 * 1024 * 1024:
        raise HTTPException(413, "Archive is too large (maximum 100 MB)")

    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(400, "Invalid ZIP archive")

    predictions = []
    counts = {name: 0 for name in CLASSES}
    examples = {name: [] for name in CLASSES}
    failed = []
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    with archive:
        for item in archive.infolist():
            if item.is_dir() or not item.filename.lower().endswith(extensions):
                continue

            try:
                with archive.open(item) as f:
                    image = Image.open(f).convert("RGB")

                tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE) # размер для нейронки (батч в начале)

                with torch.inference_mode():
                    probabilities = torch.softmax(MODEL(tensor), dim=1)[0]

                index = probabilities.argmax().item()
                predicted_class = CLASSES[index]

                probs = {
                    name: round(probabilities[i].item(), 4)
                    for i, name in enumerate(CLASSES)
                }

                counts[predicted_class] += 1

                predictions.append({
                    "filename": item.filename,
                    "class": predicted_class,
                    "confidence": probs[predicted_class],
                    "probabilities": probs
                })

                if len(examples[predicted_class]) < 3:
                    image.thumbnail((160, 160))
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG")

                    encoded = base64.b64encode(
                        buffer.getvalue()
                    ).decode("utf-8")

                    examples[predicted_class].append({
                        "filename": item.filename,
                        "confidence": probs[predicted_class],
                        "image_base64": encoded
                    })

            except (UnidentifiedImageError, OSError, ValueError):
                failed.append(item.filename)

    if not predictions and not failed:
        raise HTTPException(422, "No supported images found in the archive")

    # Формируем галерею
    page = [
        "<html><head><meta charset='UTF-8'>",
        "<title>Результаты классификации</title>",
        """
        <style>
            body { font-family: Arial; margin: 30px; background: #f5f5f5; }
            .images { display: flex; flex-wrap: wrap; gap: 20px; }
            .photo { width: 200px; padding: 10px; background: white; border-radius: 8px; }
            img { width: 180px; height: 180px; object-fit: contain; }
            h2 { margin-top: 35px; }
        </style>
        </head><body>
        <h1>Результаты классификации</h1>
        """
    ]

    for name, images in examples.items():
        page.append(f"<h2>{escape(name)} — {counts[name]} изображений</h2>")
        page.append("<div class='images'>")

        if not images:
            page.append("<p>Нет изображений этого класса</p>")

        for example in images:
            page.append(f"""
                <div class="photo">
                    <img src="data:image/jpeg;base64,{example['image_base64']}">
                    <p>{escape(example['filename'])}</p>
                    <p>Уверенность: {example['confidence']:.2%}</p>
                </div>
            """)

        page.append("</div>")

    page.append("</body></html>")
    GALLERY_HTML = "".join(page)

    return {
        "total_images": len(predictions) + len(failed),
        "processed_images": len(predictions),
        "failed_images": len(failed),
        "class_counts": counts,
        "predictions": predictions,
        "gallery_url": "http://localhost:8000/gallery",
        "failed_files": failed
    }


@app.get("/gallery", response_class=HTMLResponse)
def gallery():
    return HTMLResponse(GALLERY_HTML)