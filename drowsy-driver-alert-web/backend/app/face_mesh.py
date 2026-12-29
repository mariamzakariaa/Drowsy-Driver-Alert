from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
import urllib.request
import cv2
import mediapipe as mp
import numpy as np

from .schemas import BoundingBox, FaceRegions

logger = logging.getLogger(__name__)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_LANDMARKER_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
)

# Standard MediaPipe 468-point Face Mesh landmark indices
LEFT_EYE_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
]
RIGHT_EYE_INDICES = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
]
MOUTH_INDICES = [
    61,   # left mouth corner
    291,  # right mouth corner
    13,   # upper inner lip
    14,   # lower inner lip
]


@dataclass
class ExtractedFaceCrops:
    face_detected: bool
    left_eye_crop: np.ndarray | None = None
    right_eye_crop: np.ndarray | None = None
    mouth_crop: np.ndarray | None = None
    regions: FaceRegions | None = None


class FaceMeshExtractor:
    """Detects facial landmarks with MediaPipe Face Mesh and extracts eye/mouth crops."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        landmarker_model_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")

        if self._use_solutions:
            self._backend = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            model_path = landmarker_model_path or DEFAULT_LANDMARKER_PATH
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Downloading MediaPipe FaceLandmarker model to %s", model_path)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, model_path)

            base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._last_timestamp_ms = 0
            self._backend = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        with self._lock:
            self._backend.close()

    def _extract_region(
        self,
        frame_bgr: np.ndarray,
        landmarks: list,
        indices: list[int],
        padding_ratio: float,
        width_scale: float = 1.0,
        height_scale: float = 1.0,
        y_offset_ratio: float = 0.0,
    ) -> tuple[np.ndarray | None, BoundingBox | None]:
        h, w = frame_bgr.shape[:2]
        xs = [landmarks[i].x * w for i in indices]
        ys = [landmarks[i].y * h for i in indices]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        box_w = max_x - min_x
        box_h = max_y - min_y
        if box_w <= 1.0 or box_h <= 1.0:
            return None, None

        side = max(box_w, box_h) * (1.0 + 2.0 * padding_ratio)
        crop_w = side * width_scale
        crop_h = side * height_scale
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0 + crop_h * y_offset_ratio

        x1 = max(0, int(round(cx - crop_w / 2.0)))
        y1 = max(0, int(round(cy - crop_h / 2.0)))
        x2 = min(w, int(round(cx + crop_w / 2.0)))
        y2 = min(h, int(round(cy + crop_h / 2.0)))

        if x2 - x1 < 4 or y2 - y1 < 4:
            return None, None

        crop = frame_bgr[y1:y2, x1:x2]
        bbox = BoundingBox(
            x=round(x1 / w, 4),
            y=round(y1 / h, 4),
            width=round((x2 - x1) / w, 4),
            height=round((y2 - y1) / h, 4),
        )
        return crop, bbox

    def _detect_landmarks(self, rgb: np.ndarray) -> list | None:
        with self._lock:
            if self._use_solutions:
                results = self._backend.process(rgb)
                if not results.multi_face_landmarks:
                    return None
                return results.multi_face_landmarks[0].landmark

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
            self._last_timestamp_ms = timestamp_ms
            results = self._backend.detect_for_video(mp_image, timestamp_ms)
            if not results.face_landmarks:
                return None
            return results.face_landmarks[0]

    def extract(self, frame_bgr: np.ndarray) -> ExtractedFaceCrops:
        if frame_bgr is None or frame_bgr.size == 0:
            return ExtractedFaceCrops(face_detected=False)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks = self._detect_landmarks(rgb)
        if not landmarks:
            return ExtractedFaceCrops(face_detected=False)

        left_crop, left_box = self._extract_region(
            frame_bgr, landmarks, LEFT_EYE_INDICES, padding_ratio=0.45
        )
        right_crop, right_box = self._extract_region(
            frame_bgr, landmarks, RIGHT_EYE_INDICES, padding_ratio=0.45
        )
        mouth_crop, mouth_box = self._extract_region(
            frame_bgr,
            landmarks,
            MOUTH_INDICES,
            padding_ratio=0.35,
            width_scale=1.7,
            height_scale=1.4,
            y_offset_ratio=-0.12,
        )

        if left_crop is None or right_crop is None or mouth_crop is None:
            return ExtractedFaceCrops(face_detected=False)

        return ExtractedFaceCrops(
            face_detected=True,
            left_eye_crop=left_crop,
            right_eye_crop=right_crop,
            mouth_crop=mouth_crop,
            regions=FaceRegions(
                left_eye=left_box,
                right_eye=right_box,
                mouth=mouth_box,
            ),
        )
