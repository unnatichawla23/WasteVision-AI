# ============================================================
# WASTEVISION AI - IMAGE PREDICTION PIPELINE
# ============================================================

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet18_finetune import ResNet18FineTune
from src.data_preprocessing.dataset import CATEGORIES


# ============================================================
# CONFIGURATION
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_CLASSES = len(CATEGORIES)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    transfer_checkpoint = (
        MODELS_DIR / "resnet18_transfer_best.pth"
    )

    finetune_checkpoint = (
        MODELS_DIR / "resnet18_finetune_best.pth"
    )

    model = ResNet18FineTune(
        num_classes=NUM_CLASSES,
        checkpoint_path=transfer_checkpoint
    )

    checkpoint = torch.load(
        finetune_checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("WasteVision AI model loaded successfully!")
    print("Device:", DEVICE)

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

IMAGE_TRANSFORM = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(224),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = IMAGE_TRANSFORM(image)

    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


# ============================================================
# PREDICT WASTE CATEGORY
# ============================================================

def predict_image(model, image_path):

    # Preprocess input image
    image_tensor = preprocess_image(image_path)

    # Perform prediction
    model.eval()

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    # Get predicted category
    predicted_label = CATEGORIES[predicted_class.item()]

    confidence_score = confidence.item() * 100

    return {
        "predicted_category": predicted_label,
        "confidence": round(confidence_score, 2)
    }


# ============================================================
# TEST PREDICTION PIPELINE
# ============================================================

if __name__ == "__main__":

    print("\n========== WASTEVISION AI PREDICTION ==========\n")

    # Load trained model
    model = load_model()

    # Select sample image
    sample_image = (
        PROJECT_ROOT /
        "data/raw/dataset-resized/cardboard/cardboard1.jpg"
    )

    # Predict image
    result = predict_image(model, sample_image)

    # Display results
    print("\n========== PREDICTION RESULT ==========")

    print("Image:", sample_image.name)

    print(
        "Predicted Category:",
        result["predicted_category"]
    )

    print(
        "Confidence:",
        f'{result["confidence"]:.2f}%'
    )

    print("\nPrediction completed successfully!")