from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Configurable model checkpoint paths (placeholders by default)
    eye_model_path: str = "./models/eye_mobilenetv2.pth"
    mouth_model_path: str = "./models/mouth_mobilenetv2.pth"
    model_device: str = "auto"

    # Eye closure temporal thresholds
    eye_closure_threshold_sec: float = 1.5
    eye_warning_threshold_sec: float = 0.8
    eye_sleepy_confidence_threshold: float = 0.55

    # Yawn temporal thresholds
    yawn_window_sec: float = 60.0
    yawn_frequency_threshold: int = 3
    yawn_warning_threshold: int = 2
    yawn_confidence_threshold: float = 0.60
    yawn_cooldown_sec: float = 2.0
    yawn_min_consecutive_frames: int = 2

    # Temporal smoothing (EMA alpha in (0, 1]; lower = smoother, 1.0 = no smoothing)
    smoothing_alpha: float = 0.6

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            backend_root = Path(__file__).resolve().parent.parent
            path = (backend_root / path).resolve()
        return path


settings = Settings()
