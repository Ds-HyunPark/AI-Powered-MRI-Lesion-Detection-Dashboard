from pydantic import BaseModel, Field


class PreprocessingStep(BaseModel):
    name: str
    status: str = "completed"
    description: str


class HistogramBucket(BaseModel):
    intensity: int
    count: int


class FeatureMetrics(BaseModel):
    histogram: list[HistogramBucket]
    psnr: float
    ssim: float
    mean_intensity: float
    std_intensity: float


class DetectionResult(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    points: list[list[float]]


class PredictionResult(BaseModel):
    model: str
    label: str
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    detections: list[DetectionResult] = Field(default_factory=list)


class EvaluationMetrics(BaseModel):
    model: str | None = None
    data: str | None = None
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    map50: float = Field(ge=0, le=1)
    map50_95: float = Field(ge=0, le=1)


class AnalysisResponse(BaseModel):
    filename: str
    preprocessing: list[PreprocessingStep]
    features: FeatureMetrics
    prediction: PredictionResult
    preview_image: str
    annotated_image: str | None = None
