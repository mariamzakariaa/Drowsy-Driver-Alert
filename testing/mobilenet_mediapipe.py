
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = r"C:\Users\maria\OneDrive\Documents\projects\Computer Vision\Drowny-Driver-Alert\best_mobilenetv2_mouth.pth"

IMG_SIZE = 224
CAMERA_ID = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Crop margins relative to mouth width
TOP_MARGIN = 1.3
SIDE_MARGIN = 0.5
BOTTOM_MARGIN = 0.7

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

print("Model: MobileNetV2")
print("Classes:", idx_to_class)
print("Device:", DEVICE)

# =====================================
# PREPROCESSING
# Must match training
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

# Outer lip landmarks
MOUTH_POINTS = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291, 308
]

# =====================================
# WEBCAM
# =====================================

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    face_mesh.close()
    raise RuntimeError("Could not open webcam.")

print("\nPress Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    # MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_frame)

    display = frame.copy()

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        # =================================
        # GET MOUTH LANDMARK COORDINATES
        # =================================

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

        # =================================
        # CALCULATE CROP
        # =================================

        side_padding = int(mouth_width * SIDE_MARGIN)
        top_padding = int(mouth_width * TOP_MARGIN)
        bottom_padding = int(mouth_width * BOTTOM_MARGIN)

        x1 = x_min - side_padding
        x2 = x_max + side_padding

        y1 = y_min - top_padding
        y2 = y_max + bottom_padding

        # Keep crop inside frame
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        # =================================
        # EXTRACT MOUTH CROP
        # =================================

        mouth_crop = frame[y1:y2, x1:x2]

        if mouth_crop.size > 0 and mouth_width > 0:

            # =================================
            # PREPARE MOBILE NET INPUT
            # =================================

            pil_image = Image.fromarray(
                cv2.cvtColor(
                    mouth_crop,
                    cv2.COLOR_BGR2RGB
                )
            )

            image_tensor = transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            # =================================
            # PREDICTION
            # =================================

            with torch.no_grad():

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )[0]

                prediction = probabilities.argmax().item()

                confidence = (
                    probabilities[prediction].item() * 100
                )

            label = idx_to_class[prediction]

            color = (
                (0, 255, 0)
                if label == "no_yawn"
                else (0, 0, 255)
            )

            # =================================
            # DISPLAY DETECTION
            # =================================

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

            # Show exact crop sent to MobileNetV2
            crop_preview = cv2.resize(
                mouth_crop,
                (300, 300)
            )

            cv2.imshow(
                "MobileNetV2 Input Crop",
                crop_preview
            )

            # Show crop dimensions
            cv2.putText(
                display,
                f"Crop: {x2-x1} x {y2-y1}",
                (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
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

    cv2.imshow(
        "MediaPipe + MobileNetV2 Mouth Detection",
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
