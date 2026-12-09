from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/processed")

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Consistent label-to-index mapping
CLASS_TO_IDX = {
    category: index
    for index, category in enumerate(CATEGORIES)
}

BATCH_SIZE = 16

IMAGE_SIZE = 224

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# 2. Image Transformations
# --------------------------------------------------

train_transforms = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.85, 1.0)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=15),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


eval_transforms = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# --------------------------------------------------
# 3. Custom PyTorch Dataset
# --------------------------------------------------

class WasteDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)

        self.transform = transform

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        image_path = self.data.iloc[index]["image_path"]

        label = self.data.iloc[index]["label"]

        # Load image and ensure RGB format
        image = Image.open(image_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        # Convert category into numerical label
        label = CLASS_TO_IDX[label]

        return image, label


# --------------------------------------------------
# 4. Create DataLoaders
# --------------------------------------------------

def create_dataloaders():

    train_dataset = WasteDataset(
        DATASET_PATH / "train.csv",
        transform=train_transforms
    )

    val_dataset = WasteDataset(
        DATASET_PATH / "validation.csv",
        transform=eval_transforms
    )

    test_dataset = WasteDataset(
        DATASET_PATH / "test.csv",
        transform=eval_transforms
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader


# --------------------------------------------------
# 5. Test Data Pipeline
# --------------------------------------------------

if __name__ == "__main__":

    train_loader, val_loader, test_loader = create_dataloaders()

    print("\n========== DATA PIPELINE VERIFICATION ==========\n")

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("\n========== SAMPLE BATCH ==========")

    print("Image tensor shape:", images.shape)
    print("Label tensor shape:", labels.shape)

    print("Image tensor dtype:", images.dtype)
    print("Label tensor dtype:", labels.dtype)

    print("Device available:", "CUDA" if torch.cuda.is_available() else "CPU")

    print("\nClass mapping:", CLASS_TO_IDX)

    print("\nData pipeline working successfully!")