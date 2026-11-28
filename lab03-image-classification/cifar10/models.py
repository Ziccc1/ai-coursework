"""Shared CIFAR-10 model builders."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SE(nn.Module):
    """Summarize each channel, then learn an image-dependent weight for it."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // 16, 1),
            nn.ReLU(), nn.Conv2d(channels // 16, channels, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class CNN(nn.Module):
    """Shared three-stage CNN used with and without SE."""

    def __init__(self, use_se):
        super().__init__()
        stages = []
        for in_channels, channels in zip((3, 64, 128), (64, 128, 256)):
            stages.append(nn.Sequential(
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(),
            ))
            # Keep shared convolution and classifier initialization identical across the SE pair.
            with torch.random.fork_rng(devices=[]):
                stages[-1].append(SE(channels) if use_se else nn.Identity())
        self.stages = nn.ModuleList(stages)
        self.downsample = nn.MaxPool2d(2)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))

    def forward(self, x):
        for stage in self.stages:
            x = self.downsample(stage(x))
        return self.classifier(x)


def build_model(config, initialize=True):
    if config["model"] in ("cnn", "cnn_se"):
        return CNN(use_se=config["model"] == "cnn_se")
    if config["model"] != "resnet18":
        raise ValueError(f"Unknown model: {config['model']}")
    # Build identical classifiers for equal seeds, independent of backbone initialization.
    model = resnet18(weights=None)
    if initialize and config["pretrained"]:
        pretrained = ResNet18_Weights.IMAGENET1K_V1
        model.load_state_dict(pretrained.get_state_dict(progress=True, check_hash=True))
    # Keep the pretrained convolution kernel shape while delaying downsampling.
    model.conv1.stride = (1, 1)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model
