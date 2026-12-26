import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms

from src.train_logreg import LogisticRegressionEye
from src.train_mlp import MLPEye


def build_model(arch, image_size=80):
    input_dim = image_size * image_size
    if arch == "logreg":
        return LogisticRegressionEye(input_dim)
    if arch == "mlp":
        return MLPEye(input_dim)
    raise ValueError(f"Unknown arch: {arch}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--model", choices=["mlp", "logreg"], default="mlp")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_path = Path(args.ckpt or f"results/{args.model}_eye_best.pt")

    transform = transforms.Compose([
        transforms.Resize((80, 80)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    img = Image.open(args.image_path)
    x = transform(img).unsqueeze(0).to(device)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    with torch.no_grad():
        prob_sleepy = torch.sigmoid(model(x)).item()

    label = "sleepy" if prob_sleepy >= args.threshold else "awake"
    print(f"Prediction: {label} | p(sleepy)={prob_sleepy:.4f} | model={args.model}")


if __name__ == "__main__":
    main()
