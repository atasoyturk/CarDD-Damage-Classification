"""The two compared models and their training phases."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SmallCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        blocks, channels = [], 3
        for width in [32, 64, 128]:
            blocks.extend(
                [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            )
            channels = width
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, dropout=0.3, pretrained=False):
    if name == "cnn":
        return SmallCNN(dropout)
    if name != "resnet18":
        raise ValueError(f"Unknown model: {name}")
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, 6)
    return net


def set_phase(model, name, phase):
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.train()
    if name == "resnet18" and phase == "head":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        # Frozen backbone must also freeze BatchNorm running statistics.
        model.eval()
        model.fc.train()


def cam_layer(model, name):
    return model.features[-3] if name == "cnn" else model.layer4[-1]
