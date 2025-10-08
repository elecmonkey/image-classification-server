"""Inference pipeline wiring model loading and post-processing."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Iterable, Mapping, Sequence

from utils.preprocessing import ImageDecodingError, load_image
from utils.postprocessing import merge_topk, topk_from_classification, topk_from_detections


class InferenceError(RuntimeError):
    """Raised when the inference pipeline cannot complete."""


class InferenceEngine:
    """Wraps a YOLO model and exposes convenient prediction helpers."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        labels_path: Path | str | None = None,
        topk: int = 3,
    ) -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.model_path = Path(model_path) if model_path else self.base_dir / "models" / "yolov8s.pt"
        self.labels_path = Path(labels_path) if labels_path else self.base_dir / "labels.json"
        self.topk = topk

        self._model = None
        self._model_lock = Lock()
        self._labels = self._load_labels()

    def _load_labels(self) -> Sequence[str]:
        if not self.labels_path.exists():
            raise InferenceError(f"Label file not found at {self.labels_path}")

        with self.labels_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if isinstance(payload, dict):
            try:
                return {int(key): str(value) for key, value in payload.items()}
            except ValueError as exc:
                raise InferenceError("Label file keys must be integers or numeric strings") from exc

        if isinstance(payload, list):
            return payload

        raise InferenceError("Unsupported label file format")

    def _ensure_model(self):  # type: ignore[no-untyped-def]
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model

            if not self.model_path.exists():
                raise InferenceError(
                    "Model weights not found. Expected file at "
                    f"{self.model_path}. Please download yolov8s.pt and place it there."
                )

            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - environment guard
                raise InferenceError(
                    "Ultralytics not installed. Install dependencies from requirements.txt first."
                ) from exc

            self._model = YOLO(str(self.model_path))

        return self._model

    def predict(self, image_bytes: bytes, topk: int | None = None) -> list[dict[str, float | str]]:
        """Run inference on a single image payload."""

        active_topk = topk or self.topk

        try:
            image = load_image(image_bytes)
        except ImageDecodingError as exc:
            raise InferenceError(str(exc)) from exc

        model = self._ensure_model()

        try:
            results = model(image, verbose=False)
        except Exception as exc:  # pragma: no cover - runtime guard
            raise InferenceError("Model inference failed") from exc

        # ``results`` is usually a list with one item per input image.
        first_result = results[0] if isinstance(results, (list, tuple)) else results

        try:
            detection_topk = topk_from_detections(first_result, self._labels, active_topk)
            classification_topk = topk_from_classification(first_result, self._labels, active_topk)
        except Exception as exc:  # pragma: no cover - defensive guard
            raise InferenceError("Post-processing failed") from exc

        return merge_topk(detection_topk, classification_topk, active_topk)

    def predict_many(self, images: Iterable[bytes], topk: int | None = None) -> list[list[dict[str, float | str]]]:
        """Run inference on a batch of image payloads."""

        return [self.predict(image, topk=topk) for image in images]


_ENGINE_INSTANCE: InferenceEngine | None = None
_ENGINE_LOCK = Lock()


def get_inference_engine() -> InferenceEngine:
    """Return a singleton inference engine instance."""

    global _ENGINE_INSTANCE

    if _ENGINE_INSTANCE is not None:
        return _ENGINE_INSTANCE

    with _ENGINE_LOCK:
        if _ENGINE_INSTANCE is None:
            _ENGINE_INSTANCE = InferenceEngine()

    return _ENGINE_INSTANCE
