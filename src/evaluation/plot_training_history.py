import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


def plot_history(filename, model_name):

    history_path = RESULTS_DIR / filename

    # Load training history
    history = pd.read_csv(history_path)

    print(f"\nGenerating graphs for {model_name}...")

    # Generate loss graph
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

    loss_filename = model_name.lower().replace(" ", "_") + "_loss.png"

    plt.savefig(RESULTS_DIR / loss_filename, dpi=300)
    plt.close()

    # Generate accuracy graph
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

    accuracy_filename = model_name.lower().replace(" ", "_") + "_accuracy.png"

    plt.savefig(RESULTS_DIR / accuracy_filename, dpi=300)
    plt.close()

    print(f"{model_name} graphs saved successfully!")


if __name__ == "__main__":

    plot_history(
        "custom_cnn_history.csv",
        "custom_cnn"
    )

    plot_history(
        "resnet18_transfer_history.csv",
        "resnet18_transfer"
    )

    plot_history(
        "resnet18_finetune_history.csv",
        "resnet18_finetune"
    )

    print("\nAll four training graphs generated successfully!")