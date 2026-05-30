import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import AnalysisResponse, EvaluationMetrics
from app.services.image_pipeline import analyze_mri_image, draw_detections
from app.services.model_service import predict_condition


METRICS_PATH = Path(__file__).resolve().parent / "models" / "obb" / "metrics.json"

app = FastAPI(title="Medical Image Analysis API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/evaluation", response_model=EvaluationMetrics)
def evaluation_metrics() -> EvaluationMetrics:
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics are not available. Train the YOLO model or run validation first.",
        )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return EvaluationMetrics(**metrics)


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)) -> AnalysisResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pipeline_result = analyze_mri_image(contents)
    prediction = predict_condition(pipeline_result.inference_image)
    annotated_image = (
        draw_detections(pipeline_result.inference_image, prediction.detections)
        if prediction.detections
        else None
    )

    return AnalysisResponse(
        filename=file.filename or "uploaded-image",
        preprocessing=pipeline_result.preprocessing,
        features=pipeline_result.features,
        prediction=prediction,
        preview_image=pipeline_result.preview_image,
        annotated_image=annotated_image,
    )
