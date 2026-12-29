
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\maria\OneDrive\Documents\projects\Computer Vision\Drowny-Driver-Alert\best_eye_cnn.pth"
IMG_SIZE = 96
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- MODEL ----------------
class EyeCNN(nn.Module):
    def __init__(self):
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
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ---------------- LOAD MODEL ----------------
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = EyeCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

class_to_idx = checkpoint["class_to_idx"]
idx_to_class = {v: k for k, v in class_to_idx.items()}

print("Loaded classes:", class_to_idx)
print("Device:", DEVICE)

# ---------------- PREPROCESSING ----------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Press C to select an eye region.")
print("Press R to reset selection.")
print("Press Q to quit.")

selected_roi = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()

    if selected_roi is not None:
        x, y, w, h = selected_roi
        eye_crop = frame[y:y+h, x:x+w]

        if eye_crop.size > 0:
            pil_image = Image.fromarray(
                cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
            )

            image_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, prediction = probabilities.max(1)

            label = idx_to_class[prediction.item()]
            confidence = confidence.item() * 100

            color = (
                (0, 255, 0) if label == "awake"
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

    cv2.imshow("Real-Time Eye CNN Test", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c"):
        roi = cv2.selectROI("Select Eye", frame, False)
        cv2.destroyWindow("Select Eye")

        if roi[2] > 0 and roi[3] > 0:
            selected_roi = tuple(map(int, roi))

    elif key == ord("r"):
        selected_roi = None

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
