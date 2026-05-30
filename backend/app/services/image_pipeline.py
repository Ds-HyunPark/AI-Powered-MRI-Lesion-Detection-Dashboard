import base64
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.schemas import DetectionResult, FeatureMetrics, HistogramBucket, PreprocessingStep


@dataclass
class PipelineResult:
    inference_image: np.ndarray
    normalized_image: np.ndarray
    preprocessing: list[PreprocessingStep]
    features: FeatureMetrics
    preview_image: str


def analyze_mri_image(image_bytes: bytes) -> PipelineResult:
    original = _decode_grayscale(image_bytes)
    resized_original = cv2.resize(original, (224, 224), interpolation=cv2.INTER_AREA)

    gamma = _gamma_correction(resized_original, gamma=1.2)
    clahe = _apply_clahe(gamma)
    denoised = cv2.fastNlMeansDenoising(clahe, None, h=8, templateWindowSize=7, searchWindowSize=21)
    normalized = cv2.normalize(denoised, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    histogram = _histogram(normalized)
    psnr = float(peak_signal_noise_ratio(resized_original, normalized, data_range=255))
    ssim = float(structural_similarity(resized_original, normalized, data_range=255))

    return PipelineResult(
        inference_image=original,
        normalized_image=normalized,
        preprocessing=[
            PreprocessingStep(
                name="Gamma Correction",
                description="Adjusted luminance to make subtle tissue contrast easier to inspect.",
            ),
            PreprocessingStep(
                name="CLAHE",
                description="Enhanced local contrast while limiting over-amplification.",
            ),
            PreprocessingStep(
                name="Noise Reduction",
                description="Reduced local noise with non-local means denoising.",
            ),
            PreprocessingStep(
                name="Resize / Normalize",
                description="Resized to 224x224 and normalized pixel intensity to 0-255.",
            ),
        ],
        features=FeatureMetrics(
            histogram=histogram,
            psnr=round(psnr, 4),
            ssim=round(ssim, 4),
            mean_intensity=round(float(np.mean(normalized)), 4),
            std_intensity=round(float(np.std(normalized)), 4),
        ),
        preview_image=_encode_png_data_url(normalized),
    )


def _decode_grayscale(image_bytes: bytes) -> np.ndarray:
    raw = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Could not decode image.")
    return image


def _gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((value / 255.0) ** inv_gamma) * 255 for value in range(256)]).astype("uint8")
    return cv2.LUT(image, table)


def _apply_clahe(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def _histogram(image: np.ndarray) -> list[HistogramBucket]:
    counts, bins = np.histogram(image, bins=32, range=(0, 256))
    return [
        HistogramBucket(intensity=int(bins[index]), count=int(count))
        for index, count in enumerate(counts)
    ]


def _encode_png_data_url(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode processed image.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def draw_detections(image: np.ndarray, detections: list[DetectionResult]) -> str:
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    for detection in detections:
        points = np.array(detection.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [points], isClosed=True, color=(57, 208, 124), thickness=2)

        label_x = int(points[:, 0, 0].min())
        label_y = max(int(points[:, 0, 1].min()) - 8, 18)
        text = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(
            canvas,
            text,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (57, 208, 124),
            1,
            cv2.LINE_AA,
        )

    return _encode_png_data_url(canvas)
