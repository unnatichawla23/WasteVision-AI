# ============================================================
# WASTEVISION AI - GRAD-CAM EXPLAINABILITY
# ============================================================

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

# Project imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet18_finetune import ResNet18FineTune
from src.data_preprocessing.dataset import CATEGORIES


# ============================================================
# CONFIGURATION
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# GRAD-CAM CLASS
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Store hook handles so they can be removed later
        self.activation_handle = (
            self.target_layer.register_forward_hook(
                self.save_activations
            )
        )

        self.gradient_handle = (
            self.target_layer.register_forward_hook(
                self.save_gradients
            )
        )

    def save_activations(self, module, input, output):

        self.activations = output

    def save_gradients(self, module, input, output):

        # Register gradient hook only when gradients are enabled
        if output.requires_grad:

            output.register_hook(
                self.save_gradient_values
            )

    def save_gradient_values(self, gradients):

        self.gradients = gradients

    def generate(self, input_tensor, class_index=None):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            # Forward pass
            output = self.model(input_tensor)

            if class_index is None:
                class_index = output.argmax(dim=1).item()

            # Score for predicted class
            score = output[:, class_index]

            # Backward pass
            score.backward()

        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError(
                "Grad-CAM failed to capture gradients or activations."
            )

        # Calculate channel importance weights
        weights = torch.mean(
            gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Generate Grad-CAM
        cam = torch.sum(
            weights * activations,
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        # Resize heatmap
        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze()

        # Normalize heatmap
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu().numpy()

    def remove_hooks(self):

        self.activation_handle.remove()
        self.gradient_handle.remove()

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_trained_model():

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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("ResNet18 Fine-Tuning model loaded successfully!")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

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


def prepare_image(image_path):

    image = Image.open(image_path).convert("RGB")

    input_tensor = IMAGE_TRANSFORM(image)

    input_tensor = input_tensor.unsqueeze(0)

    return image, input_tensor.to(DEVICE)


# ============================================================
# GENERATE GRAD-CAM VISUALISATION
# ============================================================

def generate_gradcam(model, image_path):

    original_image, input_tensor = prepare_image(image_path)

    # First, get prediction and confidence
    # before registering Grad-CAM hooks.

    model.eval()

    with torch.no_grad():
        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        predicted_class = outputs.argmax(dim=1).item()

        confidence = probabilities[0, predicted_class].item()

    predicted_label = CATEGORIES[predicted_class]

    # Select final convolutional block
    target_layer = model.model.layer4[-1]

    gradcam = GradCAM(model, target_layer)

    try:
        heatmap = gradcam.generate(
            input_tensor,
            class_index=predicted_class
        )

    finally:
        gradcam.remove_hooks()

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        (original_image.width, original_image.height)
    )

    # Convert heatmap to 8-bit format
    heatmap = np.uint8(255 * heatmap)

    # Apply colour map
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Convert original image to OpenCV format
    original = np.array(original_image)

    original = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    return (
        original,
        heatmap,
        overlay,
        predicted_label,
        confidence
    )

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\n========== WASTEVISION AI GRAD-CAM ==========\n")

    # Load trained model
    model = load_trained_model()

    # Select sample image
    image_folder = (
        PROJECT_ROOT / "data/raw/dataset-resized/cardboard"
    )

    image_files = sorted([
        path for path in image_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_files:
        raise FileNotFoundError(
            f"No sample images found in {image_folder}"
        )

    sample_image = image_files[0]

    print("\nSelected image:", sample_image.name)

    # Generate Grad-CAM
    (
        original,
        heatmap,
        overlay,
        predicted_label,
        confidence
    ) = generate_gradcam(
        model,
        sample_image
    )

    print("\n========== PREDICTION RESULTS ==========")

    print("Predicted Category:", predicted_label)

    print(f"Confidence: {confidence * 100:.2f}%")

    # Display visualisations
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)

    plt.imshow(
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    )

    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)

    plt.imshow(
        cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    )

    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)

    plt.imshow(
        cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    )

    plt.title(
        f"Grad-CAM Overlay\nPrediction: {predicted_label}"
    )

    plt.axis("off")

    plt.tight_layout()

    # Save visualisation
    output_path = (
        RESULTS_DIR / "gradcam_visualization.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

    print("\nGrad-CAM visualization saved successfully!")
    print("Output:", output_path)