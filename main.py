"""FastAPI application exposing the AI-CLS prediction endpoints."""

from __future__ import annotations

import logging
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from inference import InferenceError, get_inference_engine

logger = logging.getLogger("ai_cls")

app = FastAPI(title="AI-CLS", version="1.0.0")

# Allow the service to be called from any origin by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_BATCH_SIZE = 3


def _validate_upload(upload: UploadFile) -> None:
    if upload.content_type and not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only image files are supported")


async def _read_upload(upload: UploadFile) -> bytes:
    contents = await upload.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty")
    return contents


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple readiness probe."""

    return {"status": "ok"}


@app.post("/predict-category")
async def predict_category(image: UploadFile = File(...)) -> dict[str, object]:
    """Return the top-3 predicted labels for a single image."""

    _validate_upload(image)
    payload = await _read_upload(image)

    try:
        predictions = get_inference_engine().predict(payload)
    except InferenceError as exc:
        logger.exception("Prediction failed for %s", image.filename)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return {
        "filename": image.filename or "unknown",
        "top3": predictions,
    }


@app.post("/predict-category-batch")
async def predict_category_batch(images: List[UploadFile] = File(...)) -> dict[str, list[dict[str, object]]]:
    """Return the top-3 predictions for up to three images."""

    if not images:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No images uploaded")

    if len(images) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"A maximum of {MAX_BATCH_SIZE} images is supported per request",
        )

    filenames: list[str] = []
    payloads: list[bytes] = []

    for image in images:
        _validate_upload(image)
        filenames.append(image.filename or "unknown")
        payloads.append(await _read_upload(image))

    try:
        batch_predictions = get_inference_engine().predict_many(payloads)
    except InferenceError as exc:
        logger.exception("Batch prediction failed for %s", filenames)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    results = []
    for filename, predictions in zip(filenames, batch_predictions):
        results.append({"filename": filename, "top3": predictions})

    return {"results": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=5101, reload=False)
