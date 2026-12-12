"""W1A1 binary CIFAR-style ResNet-18 (Bi-Real Net + RSign) with ablation modes.

The backbone replaces all 16 hidden 3x3 convolutions with ``BinaryConv2d`` and
uses double real-valued residual shortcuts without intermediate ReLUs.  The
stem convolution, 1x1 projection downsamples, batch-normalization layers, and
classification head remain in full precision.
"""

from __future__ import annotations

import torch
from torch import nn

from .binary_layers import BinaryConv2d, BiRealBasicBlock, RSign
from .resnet_fp import MLPHead

__all__ = ["BINARY_MODES", "BinaryCIFARResNet18"]

BINARY_MODES: tuple[str, ...] = ("trained", "random_frozen_all", "random_train_bn")


class BinaryCIFARResNet18(nn.Module):
    """Binary ResNet-18 variant for 32x32 (CIFAR-100) and 64x64 (spectrogram) inputs."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 100,
        hidden_dim: int = 256,
        mode: str = "trained",
    ) -> None:
        super().__init__()
        if mode not in BINARY_MODES:
            raise ValueError(f"unknown binary mode {mode!r}; expected one of {BINARY_MODES}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.mode = mode

        self.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(64)

        self._block_in_channels = 64
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)

        self.final_relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = MLPHead(512, hidden_dim, num_classes)

        self._init_weights()
        self.configure_mode(mode)

    def _make_layer(self, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [BiRealBasicBlock(self._block_in_channels, out_channels, stride)]
        self._block_in_channels = out_channels
        for _ in range(blocks - 1):
            layers.append(BiRealBasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _backbone_modules(self) -> tuple[nn.Module, ...]:
        return (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4)

    def _backbone_batchnorms(self) -> list[nn.BatchNorm2d]:
        return [
            module
            for root in self._backbone_modules()
            for module in root.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def configure_mode(self, mode: str) -> None:
        """Configure parameter trainability and batch-norm behavior for the ablation mode."""
        if mode not in BINARY_MODES:
            raise ValueError(f"unknown binary mode {mode!r}; expected one of {BINARY_MODES}")
        self.mode = mode

        if mode == "trained":
            for parameter in self.parameters():
                parameter.requires_grad_(True)
            for bn in self._backbone_batchnorms():
                bn.train(self.training)
            return

        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, RSign):
                    module.beta.zero_()

        for root in self._backbone_modules():
            for parameter in root.parameters():
                parameter.requires_grad_(False)

        for parameter in self.head.parameters():
            parameter.requires_grad_(True)

        if mode == "random_frozen_all":
            self.apply_train_mode_constraints()
        elif mode == "random_train_bn":
            for bn in self._backbone_batchnorms():
                for parameter in bn.parameters():
                    parameter.requires_grad_(True)
                bn.train(self.training)

    def apply_train_mode_constraints(self) -> None:
        """Keep frozen backbone batch-normalization layers in evaluation mode."""
        if self.mode == "random_frozen_all":
            for bn in self._backbone_batchnorms():
                bn.eval()

    def train(self, mode: bool = True) -> BinaryCIFARResNet18:
        super().train(mode)
        if mode:
            self.apply_train_mode_constraints()
        return self

    def binary_conv_layers(self) -> list[BinaryConv2d]:
        """Return all hidden binary 3x3 convolution layers in forward order."""
        return [
            module
            for layer in (self.layer1, self.layer2, self.layer3, self.layer4)
            for module in layer.modules()
            if isinstance(module, BinaryConv2d)
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.final_relu(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)
