import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn

from src.dataset import get_dataloaders
from src.metrics import compute_classification_metrics


class MLPEye(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            y = labels.float().to(device)

            logits = model(images)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)

            batch_preds = (torch.sigmoid(logits) >= 0.5).long()
            preds.extend(batch_preds.cpu().numpy())
            targets.extend(labels.numpy())

    metrics = compute_classification_metrics(targets, preds)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/raw/mrl_eye")
    parser.add_argument("--prefix", default="eye")
    parser.add_argument("--image-size", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main(
    data_root="data/raw/mrl_eye",
    prefix="eye",
    image_size=80,
    batch_size=128,
    epochs=10,
    lr=1e-3,
    weight_decay=1e-4,
    num_workers=0,
):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader, test_loader, class_to_idx = get_dataloaders(
        data_root=data_root,
        image_size=image_size,
        grayscale=True,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    print("Classes:", class_to_idx)

    model = MLPEye(image_size * image_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = results_dir / f"{prefix}_mlp_best.pt"
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            y = labels.float().to(device)

            optimizer.zero_grad()
            loss = criterion(model(images), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)

        train_loss /= len(train_loader.dataset)
        val = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val['loss']:.4f} | "
            f"val_acc={val['accuracy']:.4f} | "
            f"val_f1={val['f1']:.4f}"
        )

        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test = evaluate(model, test_loader, criterion, device)
    print("\nBest Val F1:", round(best_f1, 4))
    print("Test Metrics:", json.dumps(test, indent=2))

    with open(results_dir / f"{prefix}_mlp_test_metrics.json", "w") as f:
        json.dump(test, f, indent=2)


if __name__ == "__main__":
    args = parse_args()
    main(
        data_root=args.data_root,
        prefix=args.prefix,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
    )
