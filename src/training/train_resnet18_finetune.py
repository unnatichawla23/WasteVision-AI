import sys
import time
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path
from torch.optim import Adam

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing.dataset import create_dataloaders
from src.models.resnet18_finetune import ResNet18FineTune


# Configuration
NUM_EPOCHS = 30
LEARNING_RATE = 0.0001
PATIENCE = 7

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "resnet18_transfer_best.pth"
SAVE_PATH = PROJECT_ROOT / "models" / "resnet18_finetune_best.pth"
HISTORY_PATH = PROJECT_ROOT / "results" / "resnet18_finetune_history.csv"


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):

    training = optimizer is not None

    if training:
        model.train()

        # Keep frozen BatchNorm layers in evaluation mode.
        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if name.startswith(
                    ("model.bn1", "model.layer1", "model.layer2", "model.layer3")
                ):
                    module.eval()

    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    use_amp = device.type == "cuda"

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.amp.autocast(
                device_type=device.type,
                enabled=use_amp
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading datasets...")

    train_loader, val_loader, _ = create_dataloaders()

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    print("\nLoading ResNet18 Fine-Tuning model...")

    model = ResNet18FineTune(
        num_classes=6,
        checkpoint_path=CHECKPOINT_PATH
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # Optimize only trainable parameters
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    history = []

    best_val_loss = float("inf")
    patience_counter = 0

    print("\nStarting ResNet18 Fine-Tuning...\n")

    for epoch in range(NUM_EPOCHS):

        start_time = time.time()

        # Training
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler
        )

        # Validation
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_time = time.time() - start_time

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save best model based on validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, SAVE_PATH)

            print("  Best model saved!")

        else:

            patience_counter += 1

        # Save training history
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved at: {SAVE_PATH}")
    print(f"Training history saved at: {HISTORY_PATH}")


if __name__ == "__main__":
    main()