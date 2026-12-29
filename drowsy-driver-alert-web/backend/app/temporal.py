from collections import deque
from dataclasses import dataclass
import threading
import time

from .schemas import RegionPrediction, TemporalStatus, ThresholdConfig, ThresholdConfigUpdate


@dataclass
class FrameObservation:
    timestamp: float
    face_detected: bool
    left_sleepy_prob: float
    right_sleepy_prob: float
    yawn_prob: float


class TemporalDrowsinessAnalyzer:
    """Stateful sliding-window temporal analyzer for eye closure and yawning."""

    def __init__(self, config: ThresholdConfig) -> None:
        self._lock = threading.Lock()
        self._config = config
        self._history: deque[FrameObservation] = deque(maxlen=600)
        self._yawn_events: deque[float] = deque()

        # Eye closure state
        self._sleepy_start_ts: float | None = None

        # Yawn state machine (prevents counting consecutive frames of one yawn)
        self._in_yawn: bool = False
        self._consecutive_yawn_frames: int = 0
        self._last_yawn_end_ts: float | None = None

        # EMA-smoothed probabilities to reduce single-frame noise
        self._ema_left_sleepy: float | None = None
        self._ema_right_sleepy: float | None = None
        self._ema_yawn: float | None = None

    def get_config(self) -> ThresholdConfig:
        with self._lock:
            return self._config.model_copy()

    def update_config(self, patch: ThresholdConfigUpdate) -> ThresholdConfig:
        with self._lock:
            data = self._config.model_dump()
            for key, value in patch.model_dump(exclude_none=True).items():
                data[key] = value
            self._config = ThresholdConfig(**data)
            return self._config.model_copy()

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._yawn_events.clear()
            self._sleepy_start_ts = None
            self._in_yawn = False
            self._consecutive_yawn_frames = 0
            self._last_yawn_end_ts = None
            self._ema_left_sleepy = None
            self._ema_right_sleepy = None
            self._ema_yawn = None

    def _smooth(self, prev: float | None, value: float, alpha: float) -> float:
        if prev is None:
            return value
        return alpha * value + (1.0 - alpha) * prev

    def _prune_windows(self, now: float) -> None:
        yawn_cutoff = now - self._config.yawn_window_sec
        while self._yawn_events and self._yawn_events[0] < yawn_cutoff:
            self._yawn_events.popleft()

        history_cutoff = now - max(self._config.yawn_window_sec, 30.0)
        while self._history and self._history[0].timestamp < history_cutoff:
            self._history.popleft()

    def update(
        self,
        *,
        face_detected: bool,
        left_eye: RegionPrediction | None = None,
        right_eye: RegionPrediction | None = None,
        mouth: RegionPrediction | None = None,
        timestamp: float | None = None,
    ) -> TemporalStatus:
        now = time.monotonic() if timestamp is None else timestamp

        with self._lock:
            cfg = self._config
            self._prune_windows(now)

            if not face_detected or (left_eye is None and right_eye is None and mouth is None):
                # Safely reset active closure & yawn-frame streaks when face is lost
                self._sleepy_start_ts = None
                self._in_yawn = False
                self._consecutive_yawn_frames = 0
                self._ema_left_sleepy = None
                self._ema_right_sleepy = None
                self._ema_yawn = None
                self._history.append(
                    FrameObservation(
                        timestamp=now,
                        face_detected=False,
                        left_sleepy_prob=0.0,
                        right_sleepy_prob=0.0,
                        yawn_prob=0.0,
                    )
                )
                return self._build_status(eye_closure_duration_sec=0.0)

            raw_left_sleepy = (
                float(left_eye.probabilities.get("sleepy", 0.0)) if left_eye is not None else 0.0
            )
            raw_right_sleepy = (
                float(right_eye.probabilities.get("sleepy", 0.0)) if right_eye is not None else 0.0
            )
            raw_yawn = (
                float(mouth.probabilities.get("yawn", 0.0)) if mouth is not None else 0.0
            )

            self._ema_left_sleepy = self._smooth(
                self._ema_left_sleepy, raw_left_sleepy, cfg.smoothing_alpha
            )
            self._ema_right_sleepy = self._smooth(
                self._ema_right_sleepy, raw_right_sleepy, cfg.smoothing_alpha
            )
            self._ema_yawn = self._smooth(
                self._ema_yawn, raw_yawn, cfg.smoothing_alpha
            )

            self._history.append(
                FrameObservation(
                    timestamp=now,
                    face_detected=True,
                    left_sleepy_prob=self._ema_left_sleepy,
                    right_sleepy_prob=self._ema_right_sleepy,
                    yawn_prob=self._ema_yawn,
                )
            )

            # Eye closure monitoring: both eyes must indicate sleepy state
            both_eyes_sleepy = (
                self._ema_left_sleepy >= cfg.eye_sleepy_confidence_threshold
                and self._ema_right_sleepy >= cfg.eye_sleepy_confidence_threshold
            )
            if both_eyes_sleepy:
                if self._sleepy_start_ts is None:
                    self._sleepy_start_ts = now
                eye_closure_duration_sec = max(0.0, now - self._sleepy_start_ts)
            else:
                self._sleepy_start_ts = None
                eye_closure_duration_sec = 0.0

            # Yawn event monitoring with consecutive-frame debounce & cooldown
            is_yawn_frame = self._ema_yawn >= cfg.yawn_confidence_threshold
            if is_yawn_frame:
                self._consecutive_yawn_frames += 1
                cooldown_elapsed = (
                    self._last_yawn_end_ts is None
                    or (now - self._last_yawn_end_ts) >= cfg.yawn_cooldown_sec
                )
                if (
                    not self._in_yawn
                    and self._consecutive_yawn_frames >= cfg.yawn_min_consecutive_frames
                    and cooldown_elapsed
                ):
                    self._in_yawn = True
                    self._yawn_events.append(now)
            else:
                if self._in_yawn:
                    self._in_yawn = False
                    self._last_yawn_end_ts = now
                self._consecutive_yawn_frames = 0

            self._prune_windows(now)
            return self._build_status(eye_closure_duration_sec=eye_closure_duration_sec)

    def _build_status(self, eye_closure_duration_sec: float) -> TemporalStatus:
        cfg = self._config
        yawn_count = len(self._yawn_events)
        prolonged_eye_closure = eye_closure_duration_sec >= cfg.eye_closure_threshold_sec
        frequent_yawning = yawn_count >= cfg.yawn_frequency_threshold

        trigger_reasons: list[str] = []
        if prolonged_eye_closure:
            trigger_reasons.append(
                f"Prolonged eye closure ({eye_closure_duration_sec:.1f}s >= {cfg.eye_closure_threshold_sec:.1f}s)"
            )
        if frequent_yawning:
            trigger_reasons.append(
                f"Frequent yawning ({yawn_count} >= {cfg.yawn_frequency_threshold} in {cfg.yawn_window_sec:.0f}s)"
            )

        if prolonged_eye_closure or frequent_yawning:
            drowsiness_status = "Drowsy"
            alarm_active = True
        elif (
            eye_closure_duration_sec >= cfg.eye_warning_threshold_sec
            or yawn_count >= cfg.yawn_warning_threshold
            or self._in_yawn
        ):
            drowsiness_status = "Warning"
            alarm_active = False
        else:
            drowsiness_status = "Normal"
            alarm_active = False

        return TemporalStatus(
            eye_closure_duration_sec=round(eye_closure_duration_sec, 2),
            prolonged_eye_closure=prolonged_eye_closure,
            yawn_count=yawn_count,
            yawn_window_sec=cfg.yawn_window_sec,
            frequent_yawning=frequent_yawning,
            is_yawning=self._in_yawn,
            drowsiness_status=drowsiness_status,
            trigger_reasons=trigger_reasons,
            alarm_active=alarm_active,
        )
