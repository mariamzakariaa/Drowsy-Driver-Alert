
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np

# =========================
# CONFIGURATION
# =========================

MODEL_PATH = "best_mouth_cnn.pth"
IMG_SIZE = 96
CAMERA_ID = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Crop adjustment
# Increase TOP_MARGIN if you need more of the nose.
TOP_MARGIN = 0.7
SIDE_MARGIN = 0.4
BOTTOM_MARGIN = 0.8

# =========================
# CNN ARCHITECTURE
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
# LOAD TRAINED MODEL
# =========================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = MouthCNN(num_classes=2).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

idx_to_class = {
    v: k for k, v in checkpoint["class_to_idx"].items()
}

print("Classes:", idx_to_class)
print("Device:", DEVICE)

# =========================
# PREPROCESSING
# Must match training
# =========================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

# =========================
# MEDIAPIPE FACE MESH
# =========================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Outer lip landmarks
MOUTH_POINTS = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291, 308
]

# Nose landmarks used to extend the crop upwards
NOSE_POINTS = [1, 2, 98, 327]

# =========================
# WEBCAM
# =========================

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

print("\nPress Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    # MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    display = frame.copy()

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        # Get mouth landmark coordinates
        mouth_coords = []

        for idx in MOUTH_POINTS:
            landmark = face_landmarks.landmark[idx]

            px = int(landmark.x * w)
            py = int(landmark.y * h)

            mouth_coords.append((px, py))

        # Get nose landmark coordinates
        nose_coords = []

        for idx in NOSE_POINTS:
            landmark = face_landmarks.landmark[idx]

            px = int(landmark.x * w)
            py = int(landmark.y * h)

            nose_coords.append((px, py))

        # Mouth bounding box
        mouth_x = [p[0] for p in mouth_coords]
        mouth_y = [p[1] for p in mouth_coords]

        x_min = min(mouth_x)
        x_max = max(mouth_x)
        y_min = min(mouth_y)
        y_max = max(mouth_y)

        mouth_width = x_max - x_min

        # Calculate crop margins using mouth width
        side_padding = int(mouth_width * SIDE_MARGIN)
        top_padding = int(mouth_width * TOP_MARGIN)
        bottom_padding = int(mouth_width * BOTTOM_MARGIN)

        # Crop boundaries
        x1 = x_min - side_padding
        x2 = x_max + side_padding

        y1 = y_min - top_padding
        y2 = y_max + bottom_padding

        # Keep coordinates inside frame
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        # Extract crop
        mouth_crop = frame[y1:y2, x1:x2]

        print(
            f"Crop: width={x2-x1}, height={y2-y1}, "
            f"top={top_padding}, sides={side_padding}, "
            f"bottom={bottom_padding}"
        )

        if mouth_crop.size > 0:

            # Prepare CNN input
            pil_image = Image.fromarray(
                cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2RGB)
            )

            image_tensor = transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            # Prediction
            with torch.no_grad():

                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

                prediction = probabilities.argmax().item()
                confidence = probabilities[prediction].item() * 100

            label = idx_to_class[prediction]

            color = (
                (0, 255, 0)
                if label == "no_yawn"
                else (0, 0, 255)
            )

            # Draw crop rectangle
            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                display,
                f"{label}: {confidence:.1f}%",
                (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            # Show actual crop sent to CNN
            cv2.imshow(
                "Actual Mouth Crop",
                cv2.resize(mouth_crop, (300, 300))
            )

    else:
        cv2.putText(
            display,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("MediaPipe Mouth Detection", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# =========================
# CLEANUP
# =========================

cap.release()
face_mesh.close()

cv2.destroyAllWindows()
