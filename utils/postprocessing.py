"""Helpers for transforming raw model outputs into API responses."""

from __future__ import annotations

from typing import Iterable, List, Mapping, Sequence


class PostprocessingError(RuntimeError):
    """Raised when inference results cannot be parsed."""


def resolve_label(label_index: int, labels: Sequence[str] | Mapping[int, str]) -> str:
    """Translate a numerical label into its human readable name."""

    if isinstance(labels, Mapping):
        return labels.get(label_index, str(label_index))

    if 0 <= label_index < len(labels):
        return labels[label_index]

    return str(label_index)


def normalize_confidences(entries: Iterable[tuple[int, float]]) -> list[tuple[int, float]]:
    """Normalise confidence scores so that they sum to 1.0 when possible."""

    entries = list(entries)
    total = sum(score for _, score in entries)
    if total <= 0:
        return entries

    return [(label_idx, score / total) for label_idx, score in entries]


def topk_from_detections(result, labels: Sequence[str] | Mapping[int, str], topk: int) -> List[dict[str, float | str]]:
    """Extract the top-k labels from YOLO detection results."""

    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.cls is None or boxes.conf is None:
        return []

    allowed_labels = set(labels.keys()) if isinstance(labels, Mapping) else None

    # YOLO returns tensors; convert them to Python numbers.
    try:
        classes = boxes.cls.tolist()
        confidences = boxes.conf.tolist()
    except Exception as exc:  # pragma: no cover - defensive conversion path
        raise PostprocessingError("Unable to parse detection tensors") from exc

    aggregated: dict[int, float] = {}
    for raw_cls, raw_conf in zip(classes, confidences):
        label_idx = int(raw_cls)
        confidence = float(raw_conf)
        if allowed_labels is not None and label_idx not in allowed_labels:
            continue
        best = aggregated.get(label_idx, 0.0)
        if confidence > best:
            aggregated[label_idx] = confidence

    if not aggregated:
        return []

    sorted_pairs = sorted(aggregated.items(), key=lambda item: item[1], reverse=True)[:topk]
    normalized_pairs = normalize_confidences(sorted_pairs)

    return [
        {
            "label": resolve_label(label_idx, labels),
            "confidence": confidence,
        }
        for label_idx, confidence in normalized_pairs
    ]


def topk_from_classification(result, labels: Sequence[str] | Mapping[int, str], topk: int) -> List[dict[str, float | str]]:
    """Extract the top-k labels from YOLO classification results if available."""

    probs = getattr(result, "probs", None)
    if probs is None:
        return []

    data = getattr(probs, "data", None)
    if data is None:
        return []

    # ``data`` is typically a torch.Tensor. We only rely on a minimal subset of its API.
    top_values, top_indices = data.topk(topk)

    allowed_labels = set(labels.keys()) if isinstance(labels, Mapping) else None
    entries: list[tuple[int, float]] = []
    for raw_idx, raw_value in zip(top_indices.tolist(), top_values.tolist()):
        label_idx = int(raw_idx)
        if allowed_labels is not None and label_idx not in allowed_labels:
            continue
        entries.append((label_idx, float(raw_value)))

    if not entries:
        return []

    top_entries = normalize_confidences(entries)

    return [
        {
            "label": resolve_label(label_idx, labels),
            "confidence": confidence,
        }
        for label_idx, confidence in top_entries
    ]


def merge_topk(detection_topk: Sequence[dict[str, float | str]], classification_topk: Sequence[dict[str, float | str]], topk: int) -> List[dict[str, float | str]]:
    """Combine detection and classification results, preferring detection when available."""

    if detection_topk:
        return list(detection_topk)[:topk]

    if classification_topk:
        return list(classification_topk)[:topk]

    return []
