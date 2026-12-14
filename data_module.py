
import json
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# 1. Image Dataset
class FlowerDataset(Dataset):

    def __init__(self, csv_file, data_dir, split, transform=None):

        self.data_dir = Path(data_dir)
        self.transform = transform

        # Read CSV file
        df = pd.read_csv(csv_file)

        # Select the required split
        self.df = df[df["split"] == split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"No images found for split: {split}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        # Load image
        image_path = self.data_dir / row["image_path"]
        image = Image.open(image_path).convert("RGB")

        # Get label
        label = int(row["label"])

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, label


# 2. Image Transformations
def get_transforms(image_size=224):

    # Training transformations with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Validation and Test transformations
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, eval_transform


# 3. Create DataLoaders
def create_dataloaders(
    data_dir,
    batch_size=32,
    image_size=224,
    num_workers=2
):

    data_dir = Path(data_dir)

    csv_file = data_dir / "split.csv"

    train_transform, eval_transform = get_transforms(image_size)

    # Create datasets
    train_dataset = FlowerDataset(
        csv_file, data_dir, "train", train_transform
    )

    val_dataset = FlowerDataset(
        csv_file, data_dir, "validation", eval_transform
    )

    test_dataset = FlowerDataset(
        csv_file, data_dir, "test", eval_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader


# 4. Load class names
def load_classes(data_dir):

    classes_path = Path(data_dir) / "classes.json"

    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    return classes
