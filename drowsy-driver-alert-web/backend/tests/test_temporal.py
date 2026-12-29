import pytest

from app.schemas import RegionPrediction, ThresholdConfig
from app.temporal import TemporalDrowsinessAnalyzer


def _eye_pred(sleepy_prob: float) -> RegionPrediction:
    awake_prob = round(1.0 - sleepy_prob, 4)
    label = "sleepy" if sleepy_prob >= 0.5 else "awake"
    return RegionPrediction(
        label=label,
        confidence=max(sleepy_prob, awake_prob),
        probabilities={"awake": awake_prob, "sleepy": sleepy_prob},
    )


def _mouth_pred(yawn_prob: float) -> RegionPrediction:
    no_yawn_prob = round(1.0 - yawn_prob, 4)
    label = "yawn" if yawn_prob >= 0.5 else "no_yawn"
    return RegionPrediction(
        label=label,
        confidence=max(yawn_prob, no_yawn_prob),
        probabilities={"no_yawn": no_yawn_prob, "yawn": yawn_prob},
    )


def _make_config(**overrides) -> ThresholdConfig:
    defaults = dict(
        eye_closure_threshold_sec=1.5,
        eye_warning_threshold_sec=0.8,
        eye_sleepy_confidence_threshold=0.55,
        yawn_window_sec=60.0,
        yawn_frequency_threshold=3,
        yawn_warning_threshold=2,
        yawn_confidence_threshold=0.60,
        yawn_cooldown_sec=2.0,
        yawn_min_consecutive_frames=2,
        smoothing_alpha=1.0,  # disable smoothing for deterministic unit tests
    )
    defaults.update(overrides)
    return ThresholdConfig(**defaults)


def test_prolonged_eye_closure_triggers_and_resets():
    analyzer = TemporalDrowsinessAnalyzer(_make_config())

    # t=0.0: both eyes sleepy -> starts timer, Normal
    s0 = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.9),
        right_eye=_eye_pred(0.9),
        mouth=_mouth_pred(0.1),
        timestamp=0.0,
    )
    assert s0.eye_closure_duration_sec == 0.0
    assert s0.drowsiness_status == "Normal"
    assert not s0.alarm_active

    # t=0.9: Warning threshold (0.8s)
    s1 = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.9),
        right_eye=_eye_pred(0.85),
        mouth=_mouth_pred(0.1),
        timestamp=0.9,
    )
    assert s1.eye_closure_duration_sec == pytest.approx(0.9, abs=0.01)
    assert s1.drowsiness_status == "Warning"
    assert not s1.alarm_active

    # t=1.6: Drowsy threshold (1.5s)
    s2 = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.9),
        right_eye=_eye_pred(0.9),
        mouth=_mouth_pred(0.1),
        timestamp=1.6,
    )
    assert s2.prolonged_eye_closure is True
    assert s2.drowsiness_status == "Drowsy"
    assert s2.alarm_active is True

    # t=2.0: Eyes return to awake -> timer resets and alarm clears
    s3 = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.1),
        right_eye=_eye_pred(0.1),
        mouth=_mouth_pred(0.1),
        timestamp=2.0,
    )
    assert s3.eye_closure_duration_sec == 0.0
    assert s3.prolonged_eye_closure is False
    assert s3.drowsiness_status == "Normal"
    assert s3.alarm_active is False


def test_single_eye_sleepy_does_not_trigger_closure():
    analyzer = TemporalDrowsinessAnalyzer(_make_config())

    for t in [0.0, 1.0, 2.0]:
        status = analyzer.update(
            face_detected=True,
            left_eye=_eye_pred(0.95),
            right_eye=_eye_pred(0.10),
            mouth=_mouth_pred(0.05),
            timestamp=t,
        )
    assert status.eye_closure_duration_sec == 0.0
    assert status.drowsiness_status == "Normal"


def test_consecutive_yawn_frames_counted_once_and_window_prunes():
    analyzer = TemporalDrowsinessAnalyzer(_make_config(yawn_window_sec=10.0))

    # Yawn 1: 5 consecutive frames from t=1.0 to t=1.8 -> counts as 1 yawn
    for t in [1.0, 1.2, 1.4, 1.6, 1.8]:
        status = analyzer.update(
            face_detected=True,
            left_eye=_eye_pred(0.1),
            right_eye=_eye_pred(0.1),
            mouth=_mouth_pred(0.9),
            timestamp=t,
        )
    assert status.yawn_count == 1
    assert status.is_yawning is True

    # Mouth closes at t=2.0
    status = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.1),
        right_eye=_eye_pred(0.1),
        mouth=_mouth_pred(0.1),
        timestamp=2.0,
    )
    assert status.yawn_count == 1
    assert status.is_yawning is False

    # Yawn 2 after cooldown (t=4.5, 4.7) -> counts as 2 (Warning)
    for t in [4.5, 4.7]:
        status = analyzer.update(
            face_detected=True,
            left_eye=_eye_pred(0.1),
            right_eye=_eye_pred(0.1),
            mouth=_mouth_pred(0.9),
            timestamp=t,
        )
    assert status.yawn_count == 2
    assert status.drowsiness_status == "Warning"

    # Mouth closes at t=5.0
    analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.1),
        right_eye=_eye_pred(0.1),
        mouth=_mouth_pred(0.1),
        timestamp=5.0,
    )

    # Yawn 3 after cooldown (t=7.5, 7.7) -> counts as 3 (Drowsy)
    for t in [7.5, 7.7]:
        status = analyzer.update(
            face_detected=True,
            left_eye=_eye_pred(0.1),
            right_eye=_eye_pred(0.1),
            mouth=_mouth_pred(0.9),
            timestamp=t,
        )
    assert status.yawn_count == 3
    assert status.frequent_yawning is True
    assert status.drowsiness_status == "Drowsy"
    assert status.alarm_active is True

    # At t=12.0, yawn 1 (recorded at t=1.2) falls outside 10s window -> count drops to 2
    status = analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.1),
        right_eye=_eye_pred(0.1),
        mouth=_mouth_pred(0.1),
        timestamp=12.0,
    )
    assert status.yawn_count == 2
    assert status.frequent_yawning is False
    assert status.alarm_active is False


def test_missing_face_resets_active_closure_safely():
    analyzer = TemporalDrowsinessAnalyzer(_make_config())
    analyzer.update(
        face_detected=True,
        left_eye=_eye_pred(0.9),
        right_eye=_eye_pred(0.9),
        mouth=_mouth_pred(0.1),
        timestamp=0.0,
    )
    s_lost = analyzer.update(face_detected=False, timestamp=1.0)
    assert s_lost.eye_closure_duration_sec == 0.0
    assert s_lost.drowsiness_status == "Normal"
    assert s_lost.alarm_active is False
