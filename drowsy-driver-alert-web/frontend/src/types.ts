export type DrowsinessStatus = 'Normal' | 'Warning' | 'Drowsy';

export interface RegionPrediction {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceRegions {
  left_eye: BoundingBox | null;
  right_eye: BoundingBox | null;
  mouth: BoundingBox | null;
}

export interface TemporalStatus {
  eye_closure_duration_sec: number;
  prolonged_eye_closure: boolean;
  yawn_count: number;
  yawn_window_sec: number;
  frequent_yawning: boolean;
  is_yawning: boolean;
  drowsiness_status: DrowsinessStatus;
  trigger_reasons: string[];
  alarm_active: boolean;
}

export interface PredictResponse {
  timestamp: number;
  face_detected: boolean;
  models_ready: boolean;
  model_error: string | null;
  left_eye: RegionPrediction | null;
  right_eye: RegionPrediction | null;
  mouth: RegionPrediction | null;
  regions: FaceRegions | null;
  temporal: TemporalStatus;
  inference_time_ms: number;
}

export interface ModelStatusInfo {
  loaded: boolean;
  path: string;
  classes: string[];
  error: string | null;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  models_ready: boolean;
  device: string;
  eye_model: ModelStatusInfo;
  mouth_model: ModelStatusInfo;
}

export interface ThresholdConfig {
  eye_closure_threshold_sec: number;
  eye_warning_threshold_sec: number;
  eye_sleepy_confidence_threshold: number;
  yawn_window_sec: number;
  yawn_frequency_threshold: number;
  yawn_warning_threshold: number;
  yawn_confidence_threshold: number;
  yawn_cooldown_sec: number;
  yawn_min_consecutive_frames: number;
  smoothing_alpha: number;
}
