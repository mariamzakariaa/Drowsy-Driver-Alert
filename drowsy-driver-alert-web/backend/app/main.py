from contextlib import asynccontextmanager
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .face_mesh import FaceMeshExtractor
from .models import DrowsinessModelRegistry
from .schemas import (
    HealthResponse,
    PredictResponse,
    TemporalStatus,
    ThresholdConfig,
    ThresholdConfigUpdate,
)
from .temporal import TemporalDrowsinessAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _initial_threshold_config() -> ThresholdConfig:
    return ThresholdConfig(
        eye_closure_threshold_sec=settings.eye_closure_threshold_sec,
        eye_warning_threshold_sec=settings.eye_warning_threshold_sec,
        eye_sleepy_confidence_threshold=settings.eye_sleepy_confidence_threshold,
        yawn_window_sec=settings.yawn_window_sec,
        yawn_frequency_threshold=settings.yawn_frequency_threshold,
        yawn_warning_threshold=settings.yawn_warning_threshold,
        yawn_confidence_threshold=settings.yawn_confidence_threshold,
        yawn_cooldown_sec=settings.yawn_cooldown_sec,
        yawn_min_consecutive_frames=settings.yawn_min_consecutive_frames,
        smoothing_alpha=settings.smoothing_alpha,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = DrowsinessModelRegistry(settings)
    registry.load_all()
    face_extractor = FaceMeshExtractor()
    analyzer = TemporalDrowsinessAnalyzer(_initial_threshold_config())

    app.state.models = registry
    app.state.face_extractor = face_extractor
    app.state.analyzer = analyzer
    logger.info("Drowsy Driver Alert backend initialized (models_ready=%s)", registry.models_ready)
    try:
        yield
    finally:
        face_extractor.close()
        logger.info("Drowsy Driver Alert backend shut down.")


app = FastAPI(
    title="Drowsy Driver Alert API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    registry: DrowsinessModelRegistry = app.state.models
    return HealthResponse(
        status="ok" if registry.models_ready else "degraded",
        models_ready=registry.models_ready,
        device=str(registry.device),
        eye_model=registry.eye_model.to_status_info(),
        mouth_model=registry.mouth_model.to_status_info(),
    )


@app.get("/api/config", response_model=ThresholdConfig)
def get_config() -> ThresholdConfig:
    analyzer: TemporalDrowsinessAnalyzer = app.state.analyzer
    return analyzer.get_config()


@app.patch("/api/config", response_model=ThresholdConfig)
def update_config(patch: ThresholdConfigUpdate) -> ThresholdConfig:
    analyzer: TemporalDrowsinessAnalyzer = app.state.analyzer
    return analyzer.update_config(patch)


@app.post("/api/reset", response_model=TemporalStatus)
def reset_temporal_state() -> TemporalStatus:
    analyzer: TemporalDrowsinessAnalyzer = app.state.analyzer
    analyzer.reset()
    return analyzer.update(face_detected=False)


@app.post("/api/predict", response_model=PredictResponse)
async def predict_frame(file: UploadFile = File(...)) -> PredictResponse:
    t_start = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty frame payload.")

    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image frame.")

    registry: DrowsinessModelRegistry = app.state.models
    face_extractor: FaceMeshExtractor = app.state.face_extractor
    analyzer: TemporalDrowsinessAnalyzer = app.state.analyzer

    extracted = face_extractor.extract(frame_bgr)
    now_ts = time.monotonic()

    if not extracted.face_detected:
        temporal = analyzer.update(face_detected=False, timestamp=now_ts)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return PredictResponse(
            timestamp=time.time(),
            face_detected=False,
            models_ready=registry.models_ready,
            model_error=registry.combined_error,
            temporal=temporal,
            inference_time_ms=elapsed_ms,
        )

    if not registry.any_model_ready:
        temporal = analyzer.update(face_detected=False, timestamp=now_ts)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return PredictResponse(
            timestamp=time.time(),
            face_detected=True,
            models_ready=False,
            model_error=registry.combined_error,
            regions=extracted.regions,
            temporal=temporal,
            inference_time_ms=elapsed_ms,
        )

    left_pred, right_pred, mouth_pred = registry.predict_available(
        extracted.left_eye_crop,
        extracted.right_eye_crop,
        extracted.mouth_crop,
    )
    temporal = analyzer.update(
        face_detected=True,
        left_eye=left_pred,
        right_eye=right_pred,
        mouth=mouth_pred,
        timestamp=now_ts,
    )
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return PredictResponse(
        timestamp=time.time(),
        face_detected=True,
        models_ready=registry.models_ready,
        model_error=registry.combined_error,
        left_eye=left_pred,
        right_eye=right_pred,
        mouth=mouth_pred,
        regions=extracted.regions,
        temporal=temporal,
        inference_time_ms=elapsed_ms,
    )
