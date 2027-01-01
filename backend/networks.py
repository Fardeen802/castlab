"""Small image classifiers trained from scratch on 64×64 grayscale images."""
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


def create_model(kind, pretrained=True):
    if kind == 'ViT':
        from backend.casting_vit import CastingViT
        return CastingViT()
    if kind == 'ANN':
        return nn.Sequential(nn.Flatten(), nn.Linear(4096, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2))
    if kind == 'CNN':
        return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 2))
    if kind == 'ResNet':
        return nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            ResidualBlock(16), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            ResidualBlock(32), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2),
        )
    if kind == 'EfficientNet':
        return EfficientNetTransfer(pretrained=pretrained)
    if kind == 'ConvNeXt':
        return ConvNeXtTransfer(pretrained=pretrained)
    if kind == 'ConvNet':  # Legacy model, retained only for old checkpoint compatibility.
        layers = []
        channels = 1
        for width in (16, 32, 64):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(),
                           nn.Conv2d(width, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.25),
                             nn.Linear(64*8*8, 128), nn.ReLU(), nn.Dropout(.25), nn.Linear(128, 2))
    raise ValueError(f'Unknown model: {kind}')


class EfficientNetTransfer(nn.Module):
    """ImageNet EfficientNet-B0 backbone with a trainable two-class head."""
    def __init__(self, pretrained=True):
        super().__init__()
        import torch
        from pathlib import Path
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        torch.hub.set_dir(str(Path(__file__).resolve().parent / '.deps/torchhub'))
        self.network = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.network.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(1280, 2))
        for parameter in self.network.features.parameters():
            parameter.requires_grad = False
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1,3,1,1))

    def extract(self, x):
        import torch.nn.functional as F
        x = F.interpolate(x.repeat(1,3,1,1), size=(224,224), mode='bilinear', align_corners=False)
        return self.network.avgpool(self.network.features((x-self.mean)/self.std)).flatten(1)

    def forward(self, x):
        return self.network.classifier(self.extract(x))


class ConvNeXtTransfer(nn.Module):
    """Standard ConvNeXt-Tiny with frozen ImageNet features and a casting head."""
    def __init__(self, pretrained=True):
        super().__init__()
        import torch
        from pathlib import Path
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
        torch.hub.set_dir(str(Path(__file__).resolve().parent / '.deps/torchhub'))
        self.network = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        for parameter in self.network.parameters():
            parameter.requires_grad = False
        self.network.classifier[2] = nn.Linear(768, 2)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1,3,1,1))

    def extract(self, x):
        import torch.nn.functional as F
        x = F.interpolate(x.repeat(1,3,1,1), size=(128,128), mode='bilinear', align_corners=False)
        return self.network.avgpool(self.network.features((x-self.mean)/self.std))

    def forward(self, x):
        return self.network.classifier(self.extract(x))
