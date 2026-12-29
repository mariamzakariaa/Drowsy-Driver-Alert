from dataclasses import dataclass, field
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

from .config import Settings
from .preprocessing import preprocess_crop
from .schemas import ModelStatusInfo, RegionPrediction

logger = logging.getLogger(__name__)


def _resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _extract_class_names(checkpoint: object, default_classes: list[str]) -> list[str]:
    """Extract ordered class names from checkpoint metadata if present."""
    if not isinstance(checkpoint, dict):
        return default_classes

    if "idx_to_class" in checkpoint and isinstance(checkpoint["idx_to_class"], dict):
        idx_map = {int(k): str(v) for k, v in checkpoint["idx_to_class"].items()}
        return [idx_map[i] for i in sorted(idx_map.keys())]

    if "class_to_idx" in checkpoint and isinstance(checkpoint["class_to_idx"], dict):
        c2i = {str(k): int(v) for k, v in checkpoint["class_to_idx"].items()}
        return [cls_name for cls_name, _ in sorted(c2i.items(), key=lambda item: item[1])]

    if "classes" in checkpoint and isinstance(checkpoint["classes"], (list, tuple)):
        return [str(c) for c in checkpoint["classes"]]

    if "class_names" in checkpoint and isinstance(checkpoint["class_names"], (list, tuple)):
        return [str(c) for c in checkpoint["class_names"]]

    return default_classes


def _extract_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()

    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint:
                candidate = checkpoint[key]
                if isinstance(candidate, nn.Module):
                    return candidate.state_dict()
                if isinstance(candidate, dict):
                    return candidate
        # Assume raw state_dict
        return checkpoint

    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {k.removeprefix("module."): v for k, v in state_dict.items()}
    return state_dict


@dataclass
class LoadedMobileNetModel:
    name: str
    path: Path
    default_classes: list[str]
    model: nn.Module | None = None
    classes: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.error is None

    def load(self, device: torch.device) -> None:
        self.classes = list(self.default_classes)
        if not self.path.exists():
            self.error = f"Checkpoint file not found at: {self.path}"
            logger.warning("[%s] %s", self.name, self.error)
            return

        try:
            checkpoint = torch.load(self.path, map_location=device, weights_only=False)
            self.classes = _extract_class_names(checkpoint, self.default_classes)
            state_dict = _strip_module_prefix(_extract_state_dict(checkpoint))

            net = mobilenet_v2(weights=None)
            if "classifier.1.1.weight" in state_dict:
                net.classifier[1] = nn.Sequential(
                    nn.Dropout(p=0.2),
                    nn.Linear(net.last_channel, len(self.classes)),
                )
            else:
                net.classifier[1] = nn.Linear(net.last_channel, len(self.classes))
            net.load_state_dict(state_dict, strict=True)
            net.to(device)
            net.eval()

            self.model = net
            self.error = None
            logger.info(
                "[%s] Loaded MobileNetV2 from %s with classes=%s on %s",
                self.name,
                self.path,
                self.classes,
                device,
            )
        except Exception as exc:
            self.model = None
            self.error = f"Failed to load checkpoint ({self.path}): {exc}"
            logger.exception("[%s] %s", self.name, self.error)

    def to_status_info(self) -> ModelStatusInfo:
        return ModelStatusInfo(
            loaded=self.loaded,
            path=str(self.path),
            classes=self.classes,
            error=self.error,
        )


class DrowsinessModelRegistry:
    """Holds both MobileNetV2 models loaded once at backend startup."""

    def __init__(self, settings: Settings) -> None:
        self.device = _resolve_device(settings.model_device)
        self.eye_model = LoadedMobileNetModel(
            name="eye_model",
            path=settings.resolve_path(settings.eye_model_path),
            default_classes=["awake", "sleepy"],
        )
        self.mouth_model = LoadedMobileNetModel(
            name="mouth_model",
            path=settings.resolve_path(settings.mouth_model_path),
            default_classes=["no_yawn", "yawn"],
        )

    def load_all(self) -> None:
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.eye_model.load(self.device)
        self.mouth_model.load(self.device)
        self._warmup()

    def _warmup(self) -> None:
        dummy = torch.zeros((1, 3, 224, 224), device=self.device)
        with torch.inference_mode():
            if self.eye_model.loaded and self.eye_model.model is not None:
                self.eye_model.model(dummy)
            if self.mouth_model.loaded and self.mouth_model.model is not None:
                self.mouth_model.model(dummy)

    @property
    def models_ready(self) -> bool:
        return self.eye_model.loaded and self.mouth_model.loaded

    @property
    def any_model_ready(self) -> bool:
        return self.eye_model.loaded or self.mouth_model.loaded

    @property
    def combined_error(self) -> str | None:
        errors = [
            err for err in (self.eye_model.error, self.mouth_model.error) if err is not None
        ]
        return " | ".join(errors) if errors else None

    def _predict_batch(
        self, loaded_model: LoadedMobileNetModel, crops: list
    ) -> list[RegionPrediction]:
        if not loaded_model.loaded or loaded_model.model is None:
            raise RuntimeError(loaded_model.error or f"{loaded_model.name} is not loaded")

        tensors = torch.stack([preprocess_crop(crop) for crop in crops]).to(self.device)
        with torch.inference_mode():
            logits = loaded_model.model(tensors)
            probs_batch = torch.softmax(logits, dim=1).cpu().tolist()

        predictions: list[RegionPrediction] = []
        for probs in probs_batch:
            prob_map = {
                cls_name: round(float(prob), 4)
                for cls_name, prob in zip(loaded_model.classes, probs)
            }
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            predictions.append(
                RegionPrediction(
                    label=loaded_model.classes[best_idx],
                    confidence=round(float(probs[best_idx]), 4),
                    probabilities=prob_map,
                )
            )
        return predictions

    def predict(
        self, left_eye_crop, right_eye_crop, mouth_crop
    ) -> tuple[RegionPrediction, RegionPrediction, RegionPrediction]:
        # Batch both eyes into a single forward pass for lower latency
        left_pred, right_pred = self._predict_batch(
            self.eye_model, [left_eye_crop, right_eye_crop]
        )
        mouth_pred = self._predict_batch(self.mouth_model, [mouth_crop])[0]
        return left_pred, right_pred, mouth_pred

    def predict_available(
        self, left_eye_crop, right_eye_crop, mouth_crop
    ) -> tuple[RegionPrediction | None, RegionPrediction | None, RegionPrediction | None]:
        left_pred: RegionPrediction | None = None
        right_pred: RegionPrediction | None = None
        mouth_pred: RegionPrediction | None = None

        if self.eye_model.loaded:
            left_pred, right_pred = self._predict_batch(
                self.eye_model, [left_eye_crop, right_eye_crop]
            )
        if self.mouth_model.loaded:
            mouth_pred = self._predict_batch(self.mouth_model, [mouth_crop])[0]
        return left_pred, right_pred, mouth_pred
