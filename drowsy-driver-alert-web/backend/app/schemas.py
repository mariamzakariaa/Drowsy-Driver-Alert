from typing import Literal
from pydantic import BaseModel, Field


class RegionPrediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class FaceRegions(BaseModel):
    left_eye: BoundingBox | None = None
    right_eye: BoundingBox | None = None
    mouth: BoundingBox | None = None


class TemporalStatus(BaseModel):
    eye_closure_duration_sec: float
    prolonged_eye_closure: bool
    yawn_count: int
    yawn_window_sec: float
    frequent_yawning: bool
    is_yawning: bool
    drowsiness_status: Literal["Normal", "Warning", "Drowsy"]
    trigger_reasons: list[str]
    alarm_active: bool


class PredictResponse(BaseModel):
    timestamp: float
    face_detected: bool
    models_ready: bool
    model_error: str | None = None
    left_eye: RegionPrediction | None = None
    right_eye: RegionPrediction | None = None
    mouth: RegionPrediction | None = None
    regions: FaceRegions | None = None
    temporal: TemporalStatus
    inference_time_ms: float


class ModelStatusInfo(BaseModel):
    loaded: bool
    path: str
    classes: list[str]
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_ready: bool
    device: str
    eye_model: ModelStatusInfo
    mouth_model: ModelStatusInfo


class ThresholdConfig(BaseModel):
    eye_closure_threshold_sec: float = Field(gt=0.1, le=15.0)
    eye_warning_threshold_sec: float = Field(gt=0.05, le=15.0)
    eye_sleepy_confidence_threshold: float = Field(ge=0.1, le=0.99)
    yawn_window_sec: float = Field(ge=5.0, le=600.0)
    yawn_frequency_threshold: int = Field(ge=1, le=20)
    yawn_warning_threshold: int = Field(ge=1, le=20)
    yawn_confidence_threshold: float = Field(ge=0.1, le=0.99)
    yawn_cooldown_sec: float = Field(ge=0.0, le=30.0)
    yawn_min_consecutive_frames: int = Field(ge=1, le=10)
    smoothing_alpha: float = Field(gt=0.05, le=1.0)


class ThresholdConfigUpdate(BaseModel):
    eye_closure_threshold_sec: float | None = Field(default=None, gt=0.1, le=15.0)
    eye_warning_threshold_sec: float | None = Field(default=None, gt=0.05, le=15.0)
    eye_sleepy_confidence_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    yawn_window_sec: float | None = Field(default=None, ge=5.0, le=600.0)
    yawn_frequency_threshold: int | None = Field(default=None, ge=1, le=20)
    yawn_warning_threshold: int | None = Field(default=None, ge=1, le=20)
    yawn_confidence_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    yawn_cooldown_sec: float | None = Field(default=None, ge=0.0, le=30.0)
    yawn_min_consecutive_frames: int | None = Field(default=None, ge=1, le=10)
    smoothing_alpha: float | None = Field(default=None, gt=0.05, le=1.0)
