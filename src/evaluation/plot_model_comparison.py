import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

# Model accuracies from final test evaluation
models = [
    "Custom CNN",
    "ResNet18 Transfer Learning",
    "ResNet18 Fine-Tuning"
]

accuracies = [70.18, 79.68, 85.49]

# Create comparison chart
plt.figure(figsize=(10, 6))

bars = plt.bar(models, accuracies)

plt.title("Model Accuracy Comparison")
plt.xlabel("Deep Learning Models")
plt.ylabel("Test Accuracy (%)")

plt.ylim(0, 100)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

plt.xticks(rotation=10)
plt.tight_layout()

# Save graph
plt.savefig(
    RESULTS_DIR / "model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Model accuracy comparison graph saved successfully!")