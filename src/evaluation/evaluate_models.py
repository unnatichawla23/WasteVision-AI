import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import torch
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from src.data_preprocessing.dataset import (
    create_dataloaders,
    CATEGORIES
)

from src.models.custom_cnn import CustomCNN
from src.models.resnet18_transfer import ResNet18Transfer
from src.models.resnet18_finetune import ResNet18FineTune


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n========== WASTEVISION AI EVALUATION ==========\n")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. LOAD TEST DATASET
# --------------------------------------------------

_, _, test_loader = create_dataloaders()

print("\nTest dataset loaded successfully!")

print("Total test images:", len(test_loader.dataset))
print("Number of batches:", len(test_loader))
print("Classes:", CATEGORIES)

# --------------------------------------------------
# 3. LOAD TRAINED MODEL CHECKPOINTS
# --------------------------------------------------

def load_custom_cnn():

    model = CustomCNN(num_classes=6)

    checkpoint = torch.load(
        MODELS_DIR / "custom_cnn_best.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(DEVICE)


def load_resnet18_transfer():

    model = ResNet18Transfer(num_classes=6)

    checkpoint = torch.load(
        MODELS_DIR / "resnet18_transfer_best.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(DEVICE)


def load_resnet18_finetune():

    transfer_checkpoint = (
        MODELS_DIR / "resnet18_transfer_best.pth"
    )

    finetune_checkpoint = (
        MODELS_DIR / "resnet18_finetune_best.pth"
    )

    model = ResNet18FineTune(
        num_classes=6,
        checkpoint_path=transfer_checkpoint
    )

    checkpoint = torch.load(
        finetune_checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(DEVICE)


# --------------------------------------------------
# 4. VERIFY MODEL LOADING
# --------------------------------------------------

print("\n========== LOADING TRAINED MODELS ==========\n")

custom_cnn = load_custom_cnn()
print("Custom CNN loaded successfully!")

resnet_transfer = load_resnet18_transfer()
print("ResNet18 Transfer Learning loaded successfully!")

resnet_finetune = load_resnet18_finetune()
print("ResNet18 Fine-Tuning loaded successfully!")


# --------------------------------------------------
# 5. EVALUATE A MODEL
# --------------------------------------------------

def evaluate_model(model, model_name):

    print(f"\nEvaluating {model_name}...")

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    # Calculate accuracy
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    # Calculate precision, recall and F1-score
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    print(f"\n{model_name} Results:")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "actual_labels": all_labels,
        "predicted_labels": all_predictions
    }


# --------------------------------------------------
# 6. EVALUATE ALL THREE MODELS
# --------------------------------------------------

print("\n========== FINAL TEST EVALUATION ==========")

custom_cnn_results = evaluate_model(
    custom_cnn,
    "Custom CNN"
)

transfer_results = evaluate_model(
    resnet_transfer,
    "ResNet18 Transfer Learning"
)

finetune_results = evaluate_model(
    resnet_finetune,
    "ResNet18 Fine-Tuning"
)

# --------------------------------------------------
# 7. CLASS-WISE EVALUATION
# --------------------------------------------------

print("\n========== CLASS-WISE EVALUATION ==========")

model_results = [
    custom_cnn_results,
    transfer_results,
    finetune_results
]

for result in model_results:

    model_name = result["model_name"]

    print(f"\n\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print("=" * 60)

    # Classification report
    report = classification_report(
        result["actual_labels"],
        result["predicted_labels"],
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    # Confusion matrix
    cm = confusion_matrix(
        result["actual_labels"],
        result["predicted_labels"],
        labels=list(range(len(CATEGORIES)))
    )

    print("\nConfusion Matrix:\n")
    print(pd.DataFrame(
        cm,
        index=CATEGORIES,
        columns=CATEGORIES
    ))

    # Save classification report
    report_dict = classification_report(
        result["actual_labels"],
        result["predicted_labels"],
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    safe_name = model_name.lower().replace(" ", "_")

    report_df.to_csv(
        RESULTS_DIR / f"{safe_name}_classification_report.csv"
    )

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=CATEGORIES,
        columns=CATEGORIES
    )

    cm_df.to_csv(
        RESULTS_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    print("\nEvaluation files saved successfully!")

# --------------------------------------------------
# 8. VISUALIZE CONFUSION MATRICES
# --------------------------------------------------

def plot_confusion_matrix(result):

    model_name = result["model_name"]

    cm = confusion_matrix(
        result["actual_labels"],
        result["predicted_labels"],
        labels=list(range(len(CATEGORIES)))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


for result in model_results:
    plot_confusion_matrix(result)