from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(
    data_root="data/raw/mrl_eye",
    image_size=80,
    grayscale=True,
    batch_size=128,
    num_workers=0,
):
    root = Path(data_root)
    channels = 1 if grayscale else 3

    steps = [transforms.Resize((image_size, image_size))]
    if grayscale:
        steps.append(transforms.Grayscale(num_output_channels=1))
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * channels, [0.5] * channels),
    ])
    transform = transforms.Compose(steps)

    train_ds = datasets.ImageFolder(root / "train", transform=transform)
    val_ds = datasets.ImageFolder(root / "val", transform=transform)
    test_ds = datasets.ImageFolder(root / "test", transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_ds.class_to_idx
