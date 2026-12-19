import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    efficientnet_b0,
    resnet18,
    resnet34,
)


class PipeClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))


class LocalClassifier(PipeClassifier):
    def __init__(self, pretrained=False):
        super().__init__(pretrained)
        self.net = nn.Sequential(*list(self.net.children())[:7])
        self.net.requires_grad_(False)
        self.head = self.make_head()

    channels = 256

    def make_head(self):
        return nn.Sequential(
            nn.BatchNorm2d(self.channels),
            nn.Conv2d(self.channels, 64, 1),
            nn.ReLU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(64, 1, 1),
        )

    def features(self, x):
        return self.net((x / 255.0 - self.mean) / self.std)

    def classify(self, features):
        scores = self.head(features).flatten(1)
        return scores.topk(5, dim=1).values.mean(1)

    def forward(self, x):
        views = torch.cat([x, x.flip(3), x.flip(2), x.flip((2, 3))])
        logits = self.classify(self.features(views))
        return logits.reshape(4, -1).mean(0)


class FineTuneClassifier(LocalClassifier):
    def __init__(self, pretrained=False):
        super().__init__(pretrained)
        self.net[-1][-1].conv2.requires_grad_(True)

    def features(self, x):
        x = self.net[:-1]((x / 255.0 - self.mean) / self.std)
        residual = self.net[-1][0](x)
        block = self.net[-1][-1]
        hidden = block.relu(block.bn1(block.conv1(residual)))
        return torch.cat((hidden, residual), dim=1)

    def classify(self, features):
        hidden, residual = features.chunk(2, dim=1)
        block = self.net[-1][-1]
        x = block.relu(block.bn2(block.conv2(hidden)) + residual)
        return super().classify(x)


def weights(url):
    return torch.hub.load_state_dict_from_url(url, check_hash=True, weights_only=True, map_location="cpu")


class ResNet34Local(FineTuneClassifier):
    def __init__(self, pretrained=False):
        super().__init__()
        net = resnet34()
        if pretrained:
            net.load_state_dict(weights(ResNet34_Weights.DEFAULT.url))
        self.net = nn.Sequential(*list(net.children())[:7]).requires_grad_(False)
        self.net[-1][-1].conv2.requires_grad_(True)

    def features(self, x):
        x = self.net[:-1]((x / 255.0 - self.mean) / self.std)
        residual = self.net[-1][:-1](x)
        block = self.net[-1][-1]
        hidden = block.relu(block.bn1(block.conv1(residual)))
        return torch.cat((hidden, residual), dim=1)


class EfficientLocal(LocalClassifier):
    channels = 112

    def __init__(self, pretrained=False):
        super().__init__()
        net = efficientnet_b0()
        if pretrained:
            net.load_state_dict(weights(EfficientNet_B0_Weights.DEFAULT.url))
        self.net = net.features[:6].requires_grad_(False)
        self.net[-1][-1].block[-1][0].requires_grad_(True)

    def features(self, x):
        x = self.net[:-1]((x / 255.0 - self.mean) / self.std)
        residual = self.net[-1][:-1](x)
        hidden = self.net[-1][-1].block[:-1](residual)
        return torch.cat((hidden, residual), dim=1)

    def classify(self, features):
        hidden, residual = features.split([672, self.channels], dim=1)
        x = self.net[-1][-1].block[-1](hidden) + residual
        return super().classify(x)
