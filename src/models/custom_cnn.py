import torch
import torch.nn as nn


# --------------------------------------------------
# 1. Custom CNN Architecture
# --------------------------------------------------

class CustomCNN(nn.Module):

    def __init__(self, num_classes=6):

        super(CustomCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )

        # Global spatial feature aggregation
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.ReLU(inplace=True),

            nn.Dropout(p=0.4),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.avgpool(x)

        x = self.classifier(x)

        return x


# --------------------------------------------------
# 2. Model Verification
# --------------------------------------------------

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CustomCNN(num_classes=6).to(device)

    # Create a sample batch
    sample_input = torch.randn(16, 3, 224, 224).to(device)

    # Forward pass
    output = model(sample_input)

    # Count parameters
    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n========== CUSTOM CNN VERIFICATION ==========\n")

    print("Device:", device)

    print("Input shape:", sample_input.shape)

    print("Output shape:", output.shape)

    print("Total parameters:", f"{total_params:,}")

    print("Trainable parameters:", f"{trainable_params:,}")

    print("\nModel architecture:\n")

    print(model)

    print("\nCustom CNN initialized successfully!")