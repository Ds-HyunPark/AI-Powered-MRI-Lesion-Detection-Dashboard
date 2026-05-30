from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.schemas import DetectionResult, PredictionResult


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "obb" / "best.pt"
CONFIDENCE_THRESHOLD = 0.25


@lru_cache(maxsize=1)
def _load_model() -> YOLO:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO OBB model not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


def predict_condition(image: np.ndarray) -> PredictionResult:
    model = _load_model()
    input_image = _to_rgb(image)
    results = model.predict(input_image, conf=CONFIDENCE_THRESHOLD, verbose=False)
    detections = _extract_obb_detections(results[0], model.names)

    if not detections:
        return PredictionResult(
            model=f"yolo-obb:{MODEL_PATH.name}",
            label="no_detection",
            confidence=0.0,
            probabilities={},
            detections=[],
        )

    probabilities: dict[str, float] = {}
    for detection in detections:
        probabilities[detection.label] = max(
            probabilities.get(detection.label, 0.0),
            detection.confidence,
        )

    top_detection = max(detections, key=lambda detection: detection.confidence)

    return PredictionResult(
        model=f"yolo-obb:{MODEL_PATH.name}",
        label=top_detection.label,
        confidence=round(top_detection.confidence, 4),
        probabilities={label: round(score, 4) for label, score in sorted(probabilities.items())},
        detections=detections,
    )


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape for YOLO inference: {image.shape}")


def _extract_obb_detections(result, names: dict[int, str]) -> list[DetectionResult]:
    if result.obb is None or len(result.obb) == 0:
        return []

    classes = result.obb.cls.cpu().numpy().astype(int)
    confidences = result.obb.conf.cpu().numpy()
    points = result.obb.xyxyxyxy.cpu().numpy()

    detections: list[DetectionResult] = []
    for class_id, confidence, polygon in zip(classes, confidences, points):
        detections.append(
            DetectionResult(
                label=names.get(int(class_id), str(class_id)),
                confidence=round(float(confidence), 4),
                points=[[round(float(x), 2), round(float(y), 2)] for x, y in polygon],
            )
        )
    return detections
