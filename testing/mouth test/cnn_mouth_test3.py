
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os

# =========================
# CONFIGURATION
# =========================

MODEL_PATH = "best_mouth_cnn.pth"

VIDEO_PATH = r"C:\Users\maria\Downloads\Untitled design (14).mp4"

OUTPUT_PATH = "mouth_detection_output.mp4"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_WIDTH = 1000
MAX_HEIGHT = 700

# Print predictions for the first 10 frames, then every 30 frames
DEBUG_INTERVAL = 30


# =========================
# MODEL ARCHITECTURE
# =========================

class MouthCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =========================
# LOAD MODEL
# =========================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

print("\n========== MODEL INFORMATION ==========")
print("Device:", DEVICE)
print("Classes:", checkpoint["classes"])
print("Class to index:", checkpoint["class_to_idx"])

class_to_idx = checkpoint["class_to_idx"]

if "no_yawn" not in class_to_idx or "yawn" not in class_to_idx:
    raise ValueError(
        "Checkpoint must contain 'no_yawn' and 'yawn' classes."
    )

idx_to_class = {v: k for k, v in class_to_idx.items()}

model = MouthCNN(
    num_classes=len(checkpoint["classes"])
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")


# =========================
# PREPROCESSING
# =========================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


# =========================
# OPEN VIDEO
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise ValueError("Could not open video. Check VIDEO_PATH.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

print("\n========== VIDEO INFORMATION ==========")
print("Resolution:", width, "x", height)
print("FPS:", fps)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    raise ValueError("Could not create output video.")


# =========================
# CHECK FIRST FRAME
# =========================

ret, first_frame = cap.read()

if not ret:
    raise ValueError("Could not read the video.")

print("\nUsing the entire video frame as the mouth crop.")


# =========================
# PROCESS VIDEO
# =========================

frame_number = 0

no_yawn_idx = class_to_idx["no_yawn"]
yawn_idx = class_to_idx["yawn"]

while True:

    if frame_number == 0:
        frame = first_frame.copy()
        ret = True
    else:
        ret, frame = cap.read()

    if not ret:
        break

    # Use the entire frame as the mouth crop
    mouth_crop = frame

    if mouth_crop.size == 0:
        break

    # OpenCV BGR -> RGB -> PIL
    mouth_rgb = cv2.cvtColor(
        mouth_crop,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(mouth_rgb)

    # Apply training preprocessing
    image_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

    # =========================
    # PREDICTION
    # =========================

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    no_yawn_prob = probabilities[no_yawn_idx].item() * 100
    yawn_prob = probabilities[yawn_idx].item() * 100

    predicted_idx = probabilities.argmax().item()
    predicted_class = idx_to_class[predicted_idx]
    confidence = probabilities[predicted_idx].item() * 100

    # =========================
    # DEBUG OUTPUT
    # =========================

    if frame_number < 10 or frame_number % DEBUG_INTERVAL == 0:

        print(
            f"Frame {frame_number:05d} | "
            f"Raw outputs: {outputs.cpu().numpy()} | "
            f"No Yawn: {no_yawn_prob:.2f}% | "
            f"Yawn: {yawn_prob:.2f}% | "
            f"Prediction: {predicted_class}"
        )

    # =========================
    # DISPLAY PREDICTION
    # =========================

    color = (
        (0, 0, 255)
        if predicted_class == "yawn"
        else (0, 255, 0)
    )

    cv2.putText(
        frame,
        f"Prediction: {predicted_class} ({confidence:.1f}%)",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.putText(
        frame,
        f"No Yawn: {no_yawn_prob:.1f}%",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yawn: {yawn_prob:.1f}%",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # =========================
    # DISPLAY AND SAVE
    # =========================

    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height,
        1.0
    )

    display_frame = cv2.resize(
        frame,
        (int(width * scale), int(height * scale))
    )

    cv2.imshow("Mouth CNN Video Detection", display_frame)

    # Save original-resolution frame
    out.write(frame)

    frame_number += 1

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# =========================
# CLEANUP
# =========================

cap.release()
out.release()
cv2.destroyAllWindows()

print("\n========== COMPLETED ==========")
print("Total processed frames:", frame_number)
print("Saved output to:", os.path.abspath(OUTPUT_PATH))
