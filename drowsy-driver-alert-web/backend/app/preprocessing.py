import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MEAN_TENSOR = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
_STD_TENSOR = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)


def preprocess_crop(bgr_crop: np.ndarray) -> torch.Tensor:
    """Apply the exact training preprocessing to a BGR OpenCV crop.

    Steps:
    1. Convert BGR crop to grayscale.
    2. Resize to 224 x 224.
    3. Expand grayscale to 3 channels and scale to [0, 1].
    4. Normalize with ImageNet mean and std.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        raise ValueError("Cannot preprocess an empty image crop.")

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_LINEAR)
    tensor_1ch = torch.from_numpy(resized).to(torch.float32).div_(255.0).unsqueeze(0)
    tensor_3ch = tensor_1ch.expand(3, 224, 224).clone()
    tensor_3ch.sub_(_MEAN_TENSOR).div_(_STD_TENSOR)
    return tensor_3ch
