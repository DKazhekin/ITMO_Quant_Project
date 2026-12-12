"""W1A1 binary convolution primitives (Bi-Real Net + ReActNet RSign).

All binarization operations use the strict convention ``x >= 0 -> +1.0`` and
``x < 0 -> -1.0`` so that PyTorch quantization-aware training matches bit-packed
1-bit inference kernels exactly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "ApproxSignSTE",
    "BiRealBasicBlock",
    "BinaryConv2d",
    "RSign",
    "approx_sign",
    "sign_binary",
]


def sign_binary(x: torch.Tensor) -> torch.Tensor:
    """Binarize a tensor strictly to ``{-1.0, +1.0}`` with ``0.0 -> +1.0``."""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


class ApproxSignSTE(torch.autograd.Function):
    """Bi-Real Net piecewise quadratic straight-through estimator for sign."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return sign_binary(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        x_cast = x.to(dtype=grad_output.dtype)
        mask_grad = torch.zeros_like(grad_output)
        mask_grad = torch.where((x_cast >= -1.0) & (x_cast < 0.0), 2.0 + 2.0 * x_cast, mask_grad)
        mask_grad = torch.where((x_cast >= 0.0) & (x_cast <= 1.0), 2.0 - 2.0 * x_cast, mask_grad)
        return grad_output * mask_grad


def approx_sign(x: torch.Tensor) -> torch.Tensor:
    """Apply binary sign with the Bi-Real Net piecewise quadratic STE backward."""
    return ApproxSignSTE.apply(x)


class RSign(nn.Module):
    """ReActNet learnable per-channel activation binarization threshold."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return approx_sign(x - self.beta.view(1, -1, 1, 1))

    def extra_repr(self) -> str:
        return f"channels={self.channels}"


class BinaryConv2d(nn.Module):
    """W1A1 2D convolution with RSign activation binarization and per-channel weight scaling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.rsign = RSign(in_channels)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bin = self.rsign(x)
        w_bin = sign_binary(self.weight)
        alpha = self.weight.detach().abs().mean(dim=(1, 2, 3), keepdim=True)
        if torch.is_grad_enabled():
            w_clip = self.weight.clamp(-1.0, 1.0)
            w_eff = ((w_bin - w_clip).detach() + w_clip) * alpha
        else:
            w_eff = w_bin * alpha
        return F.conv2d(x_bin, w_eff, bias=None, stride=self.stride, padding=self.padding)

    def export_binary_params(self) -> dict[str, torch.Tensor]:
        """Return detached binary weight bits, per-channel scales, and RSign thresholds."""
        weight_detached = self.weight.detach()
        return {
            "w_bits": weight_detached >= 0,
            "alpha": weight_detached.abs().mean(dim=(1, 2, 3)),
            "rsign_beta": self.rsign.beta.detach().clone(),
        }

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"
        )


class BiRealBasicBlock(nn.Module):
    """Bi-Real Net residual block with double real-valued identity shortcuts.

    No ReLU is applied between binary convolutions so that each ``RSign`` layer
    receives full signed real-valued features.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = BinaryConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = BinaryConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample: nn.Sequential | None = None
        if stride != 1 or in_channels != out_channels:
            layers: list[nn.Module] = []
            if stride != 1:
                layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
            )
            layers.append(nn.BatchNorm2d(out_channels))
            self.downsample = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut1 = self.downsample(x) if self.downsample is not None else x
        out = self.bn1(self.conv1(x)) + shortcut1
        out = self.bn2(self.conv2(out)) + out
        return out
