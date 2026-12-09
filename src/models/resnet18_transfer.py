import torch
import torch.nn as nn
from torchvision import models


class ResNet18Transfer(nn.Module):

    def __init__(self, num_classes=6):
        super(ResNet18Transfer, self).__init__()

        # Load ResNet18 with pretrained ImageNet weights
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Freeze all pretrained layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace original classification layer
        input_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ResNet18Transfer(num_classes=6).to(device)

    sample_input = torch.randn(16, 3, 224, 224).to(device)

    output = model(sample_input)

    total_params = sum(
        param.numel() for param in model.parameters()
    )

    trainable_params = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    print("\n========== RESNET18 VERIFICATION ==========")

    print(f"\nDevice: {device}")
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("\nResNet18 model initialized successfully!")