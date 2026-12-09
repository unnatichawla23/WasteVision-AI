import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing.dataset import create_dataloaders
from src.models.custom_cnn import CustomCNN


# Configuration
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 6

MODEL_PATH = PROJECT_ROOT / "models" / "custom_cnn_best.pth"
HISTORY_PATH = PROJECT_ROOT / "results" / "custom_cnn_history.csv"


def run_epoch(model, loader, criterion, optimizer, device, scaler=None):
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def main():
    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create directories
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading datasets...")
    train_loader, val_loader, _ = create_dataloaders()

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    # Initialize model
    model = CustomCNN(num_classes=6).to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # Mixed precision training for GPU
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    print("\nStarting Custom CNN training...\n")

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        # Training
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion,
            optimizer, device, scaler
        )

        # Validation
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion,
            None, device
        )

        epoch_time = time.time() - start_time

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Accuracy: {train_accuracy:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Accuracy: {val_accuracy:.4f} "
            f"| Time: {epoch_time:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, MODEL_PATH)

            print("  Best model saved!")

        else:
            epochs_without_improvement += 1

        # Save training history
        pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

        # Early stopping
        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved at: {MODEL_PATH}")
    print(f"Training history saved at: {HISTORY_PATH}")


if __name__ == "__main__":
    main()