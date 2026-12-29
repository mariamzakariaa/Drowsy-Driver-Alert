
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = r"C:\Users\maria\OneDrive\Documents\projects\Computer Vision\Drowny-Driver-Alert\best_mobilenetv2_mouth.pth"

VIDEO_PATH = r"C:\Users\maria\Downloads\Night driving yawn.mp4"

IMG_SIZE = 224

# Crop margins relative to mouth width
TOP_MARGIN = 2
SIDE_MARGIN = 0.7
BOTTOM_MARGIN = 0.8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================
# LOAD MOBILENETV2
# =====================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]
class_to_idx = checkpoint["class_to_idx"]
idx_to_class = {v: k for k, v in class_to_idx.items()}

model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, len(classes))
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

print("MobileNetV2 loaded")
print("Classes:", idx_to_class)
print("Device:", DEVICE)

# =====================================
# PREPROCESSING
# =====================================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# =====================================
# MEDIAPIPE FACE MESH
# =====================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

MOUTH_POINTS = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291, 308
]

# =====================================
# OPEN VIDEO
# =====================================

if not os.path.exists(VIDEO_PATH):
    face_mesh.close()
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    face_mesh.close()
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video FPS: {fps:.2f}")
print(f"Total frames: {total_frames}")
print("\nPress Q to quit.")

frame_number = 0

# =====================================
# PROCESS VIDEO
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_frame)

    display = frame.copy()

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        # Get mouth coordinates
        mouth_coords = []

        for idx in MOUTH_POINTS:

            landmark = face_landmarks.landmark[idx]

            px = int(landmark.x * w)
            py = int(landmark.y * h)

            mouth_coords.append((px, py))

        mouth_x = [p[0] for p in mouth_coords]
        mouth_y = [p[1] for p in mouth_coords]

        x_min = min(mouth_x)
        x_max = max(mouth_x)
        y_min = min(mouth_y)
        y_max = max(mouth_y)

        mouth_width = x_max - x_min

        # Calculate crop
        side_padding = int(mouth_width * SIDE_MARGIN)
        top_padding = int(mouth_width * TOP_MARGIN)
        bottom_padding = int(mouth_width * BOTTOM_MARGIN)

        x1 = max(0, x_min - side_padding)
        x2 = min(w, x_max + side_padding)

        y1 = max(0, y_min - top_padding)
        y2 = min(h, y_max + bottom_padding)

        mouth_crop = frame[y1:y2, x1:x2]

        if mouth_crop.size > 0 and mouth_width > 0:

            # Prepare image
            pil_image = Image.fromarray(
                cv2.cvtColor(
                    mouth_crop,
                    cv2.COLOR_BGR2RGB
                )
            )

            image_tensor = transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            # Predict
            with torch.no_grad():

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )[0]

                prediction = probabilities.argmax().item()
                confidence = probabilities[prediction].item() * 100

            label = idx_to_class[prediction]

            color = (
                (0, 255, 0)
                if label == "no_yawn"
                else (0, 0, 255)
            )

            # Draw bounding box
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

            # Show actual MobileNet input
            cv2.imshow(
                "MobileNetV2 Mouth Crop",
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

    # Show frame progress
    cv2.putText(
        display,
        f"Frame: {frame_number}/{total_frames}",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "MediaPipe + MobileNetV2 Video Test",
        display
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# =====================================
# CLEANUP
# =====================================

cap.release()
face_mesh.close()
cv2.destroyAllWindows()

print(f"\nProcessed {frame_number} frames.")
