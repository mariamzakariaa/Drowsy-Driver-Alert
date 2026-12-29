
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =========================
# CONFIGURATION
# =========================

MODEL_PATH = r"C:\Users\maria\OneDrive\Documents\projects\Computer Vision\Drowny-Driver-Alert\best_mobilenetv2_mouth.pth"

IMG_SIZE = 224
CAMERA_ID = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD MOBILENETV2
# =========================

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

# =========================
# PREPROCESSING
# Must match training
# =========================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# =========================
# WEBCAM
# =========================

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

selected_roi = None

print("\nPress C to select mouth region.")
print("Press R to reset selection.")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    display = frame.copy()

    if selected_roi is not None:

        x, y, w, h = selected_roi

        mouth_crop = frame[y:y+h, x:x+w]

        if mouth_crop.size > 0:

            pil_image = Image.fromarray(
                cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2RGB)
            )

            image_tensor = transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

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

            cv2.rectangle(
                display,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                display,
                f"{label}: {confidence:.1f}%",
                (x, max(30, y-10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            # Show the actual crop sent to MobileNetV2
            cv2.imshow(
                "MobileNetV2 Input Crop",
                cv2.resize(mouth_crop, (300, 300))
            )

    cv2.imshow("Real-Time MobileNetV2 Mouth Test", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):

        roi = cv2.selectROI(
            "Select Mouth",
            frame,
            False
        )

        cv2.destroyWindow("Select Mouth")

        if roi[2] > 0 and roi[3] > 0:
            selected_roi = tuple(map(int, roi))

    elif key == ord("r"):

        selected_roi = None
        cv2.destroyWindow("MobileNetV2 Input Crop")
        print("Mouth selection reset.")

    elif key == ord("q"):
        break

# =========================
# CLEANUP
# =========================

cap.release()
cv2.destroyAllWindows()
