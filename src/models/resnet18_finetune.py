import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path


class ResNet18FineTune(nn.Module):

    def __init__(self, num_classes=6, checkpoint_path=None):

        super(ResNet18FineTune, self).__init__()

        # Initialize ResNet18 architecture
        self.model = models.resnet18(weights=None)

        # Replace the original classification layer
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes
        )

        # Load weights learned during transfer learning
        if checkpoint_path is not None:

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )

            # Support both checkpoint dictionaries and state dictionaries
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint

            # Remove the wrapper prefix from checkpoint keys
            state_dict = {
                key.removeprefix("model."): value
                for key, value in state_dict.items()
            }

            self.model.load_state_dict(state_dict)
            
        # Freeze all layers initially
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze the final convolutional block
        for param in self.model.layer4.parameters():
            param.requires_grad = True

        # Unfreeze the classification layer
        for param in self.model.fc.parameters():
            param.requires_grad = True

    def forward(self, x):

        return self.model(x)


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    checkpoint_path = (
        PROJECT_ROOT / "models" / "resnet18_transfer_best.pth"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ResNet18FineTune(
        num_classes=6,
        checkpoint_path=checkpoint_path
    ).to(device)

    # Test model with sample input
    sample_input = torch.randn(16, 3, 224, 224).to(device)

    output = model(sample_input)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\n========== RESNET18 FINE-TUNING VERIFICATION ==========")

    print("\nDevice:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")

    print("\nTrainable layers:")

    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)

    print("\nResNet18 Fine-Tuning model initialized successfully!")