
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

MODEL_PATH = "best_mouth_cnn.pth"

# Change this to an actual image from your no_yawn folder
IMAGE_PATH = r"C:\Users\maria\OneDrive\Documents\projects\Computer Vision\Drowny-Driver-Alert\dataset\mouth\test\no_yawn\mirror_10_mirror_10-FemaleNoGlasses-Normal_f00025.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


checkpoint = torch.load(
    MODEL_PATH, map_location=DEVICE, weights_only=False
)

model = MouthCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

idx_to_class = {
    v: k for k, v in checkpoint["class_to_idx"].items()
}

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])

image = Image.open(IMAGE_PATH)
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

for i, probability in enumerate(probabilities):
    print(f"{idx_to_class[i]}: {probability.item()*100:.2f}%")
