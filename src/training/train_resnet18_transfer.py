import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


def plot_history(filename, model_name):

    history = pd.read_csv(RESULTS_DIR / filename)

    # Training vs Validation Loss
    plt.figure(figsize=(10, 5))

    plt.plot(history["epoch"], history["train_loss"], label="Training Loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation Loss")

    plt.title(f"{model_name} - Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(range(1, len(history) + 1, 2))
    plt.xlim(1, len(history))
    plt.legend()
    plt.grid(True)

    plt.savefig(
        RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_loss.png",
        dpi=300
    )

    plt.show()

    # Training vs Validation Accuracy
    plt.figure(figsize=(10, 5))

    plt.plot(history["epoch"], history["train_accuracy"], label="Training Accuracy")
    plt.plot(history["epoch"], history["val_accuracy"], label="Validation Accuracy")

    plt.title(f"{model_name} - Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(range(1, len(history) + 1, 2))
    plt.xlim(1, len(history))
    plt.legend()
    plt.grid(True)

    plt.savefig(
        RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_accuracy.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":

    plot_history(
        "custom_cnn_history.csv",
        "Custom CNN"
    )

    plot_history(
        "resnet18_transfer_history.csv",
        "ResNet18 Transfer"
    )

    print("\nAll training graphs generated successfully!")