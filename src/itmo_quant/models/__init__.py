"""Full-precision and W1A1 binary CIFAR-ResNet-18 models."""

from .binary_layers import (
    ApproxSignSTE,
    BinaryConv2d,
    BiRealBasicBlock,
    RSign,
    approx_sign,
    sign_binary,
)
from .resnet_bin import BINARY_MODES, BinaryCIFARResNet18
from .resnet_fp import BasicBlockFP, CIFARResNet18, MLPHead

__all__ = [
    "BINARY_MODES",
    "ApproxSignSTE",
    "BasicBlockFP",
    "BiRealBasicBlock",
    "BinaryCIFARResNet18",
    "BinaryConv2d",
    "CIFARResNet18",
    "MLPHead",
    "RSign",
    "approx_sign",
    "sign_binary",
]
