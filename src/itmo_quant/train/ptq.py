"""Post-training 1-bit quantization (W1A1 PTQ) for full-precision CIFAR-ResNet-18."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from itmo_quant.models import CIFARResNet18, sign_binary

from .trainer import count_parameters, evaluate_model

__all__ = [
    "PTQBinaryConv2d",
    "apply_1bit_ptq",
    "calibrate_ptq_thresholds",
    "evaluate_1bit_ptq",
]


class PTQBinaryConv2d(nn.Module):
    """Frozen W1A1 post-training quantized replacement for a 2D convolution.

    A per-channel activation threshold ``beta`` shifts post-ReLU inputs before
    applying ``sign_binary(x - beta)`` so both ``-1`` and ``+1`` activations are
    realized even on non-negative feature maps.
    """

    weight_binary: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        beta: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        detached_weight = weight.detach().clone()
        self.out_channels = int(detached_weight.shape[0])
        self.in_channels = int(detached_weight.shape[1]) * groups
        self.kernel_size = (int(detached_weight.shape[2]), int(detached_weight.shape[3]))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        self.register_buffer("weight_binary", sign_binary(detached_weight))
        self.register_buffer(
            "alpha",
            detached_weight.abs().mean(dim=(1, 2, 3), keepdim=True),
        )
        if beta is None:
            beta_tensor = torch.zeros(
                self.in_channels,
                dtype=detached_weight.dtype,
                device=detached_weight.device,
            )
        else:
            beta_tensor = beta.detach().to(
                dtype=detached_weight.dtype,
                device=detached_weight.device,
            ).clone()
            if beta_tensor.shape != (self.in_channels,):
                raise ValueError(
                    f"expected beta shape ({self.in_channels},), got {tuple(beta_tensor.shape)}"
                )
        self.register_buffer("beta", beta_tensor)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        beta: torch.Tensor | None = None,
    ) -> PTQBinaryConv2d:
        """Create a 1-bit PTQ layer from an existing ``nn.Conv2d`` module."""
        return cls(
            weight=conv.weight,
            bias=conv.bias,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            beta=beta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        threshold = self.beta.to(dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        x_bin = sign_binary(x - threshold)
        w_eff = (self.weight_binary * self.alpha).to(dtype=x.dtype, device=x.device)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype, device=x.device)
        return F.conv2d(
            x_bin,
            w_eff,
            bias=bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"
        )


def _iter_hidden_3x3_convs(model: CIFARResNet18) -> list[tuple[str, nn.Conv2d]]:
    found: list[tuple[str, nn.Conv2d]] = []
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(model, stage_name)
        for sub_name, module in stage.named_modules():
            if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                full_name = f"{stage_name}.{sub_name}" if sub_name else stage_name
                found.append((full_name, module))
    return found


@torch.inference_mode()
def calibrate_ptq_thresholds(
    fp_model: CIFARResNet18,
    calib_loader: DataLoader,
    device: torch.device | str,
    max_batches: int = 4,
) -> dict[str, torch.Tensor]:
    """Calibrate per-channel PTQ thresholds as the median of positive activations.

    Hooks are attached to the 16 hidden ``3x3`` convolutions of ``fp_model`` over
    at most ``max_batches`` batches of ``calib_loader``. Channels with no positive
    activations fall back to a small positive epsilon so zeros map to ``-1``.
    """
    resolved_device = torch.device(device)
    model_copy = copy.deepcopy(fp_model).to(resolved_device).eval()
    hidden_convs = _iter_hidden_3x3_convs(model_copy)
    if len(hidden_convs) != 16:
        raise RuntimeError(f"expected 16 hidden 3x3 convolutions, found {len(hidden_convs)}")

    samples: dict[str, list[torch.Tensor]] = {name: [] for name, _ in hidden_convs}
    handles = []

    for name, conv in hidden_convs:
        def _make_hook(layer_name: str):
            def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                # Flatten (B, C, H, W) -> (C, B*H*W) on CPU for median estimation.
                x = inputs[0].detach().float().cpu()
                samples[layer_name].append(x.permute(1, 0, 2, 3).reshape(x.shape[1], -1))

            return _hook

        handles.append(conv.register_forward_pre_hook(_make_hook(name)))

    try:
        batches_seen = 0
        for batch in calib_loader:
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            model_copy(inputs.to(device=resolved_device, dtype=torch.float32))
            batches_seen += 1
            if batches_seen >= max_batches:
                break
    finally:
        for handle in handles:
            handle.remove()

    if batches_seen == 0:
        raise ValueError("calibration loader produced no batches")

    thresholds: dict[str, torch.Tensor] = {}
    for name, _ in hidden_convs:
        merged = torch.cat(samples[name], dim=1)  # (C, N)
        beta = torch.empty(merged.shape[0], dtype=torch.float32)
        for ch in range(merged.shape[0]):
            vals = merged[ch]
            positives = vals[vals > 0.0]
            if positives.numel() > 0:
                beta[ch] = torch.median(positives)
            else:
                beta[ch] = 1e-6
        thresholds[name] = beta
    return thresholds


def _replace_hidden_3x3_convs(
    module: nn.Module,
    prefix: str,
    channel_thresholds: dict[str, torch.Tensor] | None,
) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Conv2d) and child.kernel_size == (3, 3):
            beta = None if channel_thresholds is None else channel_thresholds.get(full_name)
            setattr(module, name, PTQBinaryConv2d.from_conv2d(child, beta=beta))
            replaced += 1
        else:
            replaced += _replace_hidden_3x3_convs(child, full_name, channel_thresholds)
    return replaced


def apply_1bit_ptq(
    fp_model: CIFARResNet18,
    channel_thresholds: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    """Deep-copy a full-precision ResNet-18 and binarize its 16 hidden 3x3 convolutions.

    The stem convolution, 1x1 projection downsamples, batch-normalization
    layers, ReLU activations, and classification head are left intact and frozen.
    """
    ptq_model = copy.deepcopy(fp_model)
    replaced = 0
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(ptq_model, stage_name)
        replaced += _replace_hidden_3x3_convs(stage, stage_name, channel_thresholds)
    if replaced != 16:
        raise RuntimeError(f"expected to replace 16 hidden 3x3 convolutions, replaced {replaced}")
    ptq_model.requires_grad_(False)
    return ptq_model


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_1bit_ptq(
    fp_checkpoint_path: str | Path,
    in_channels: int,
    num_classes: int,
    test_loader: DataLoader,
    device: torch.device | str,
    calib_loader: DataLoader | None = None,
    calib_batches: int = 4,
    output_dir: str | Path | None = None,
    hidden_dim: int = 256,
) -> dict:
    """Load an FP32 checkpoint, calibrate per-channel PTQ thresholds, and evaluate."""
    checkpoint_path = Path(fp_checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"FP32 checkpoint not found: {checkpoint_path}")

    resolved_device = torch.device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    fp_model = CIFARResNet18(
        in_channels=in_channels,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
    )
    fp_model.load_state_dict(state_dict)
    total_params = count_parameters(fp_model)["total"]

    fp_eval_model = fp_model.to(resolved_device).eval()
    source_fp32 = evaluate_model(fp_eval_model, test_loader, resolved_device, fp16=False)

    thresholds = None
    if calib_loader is not None:
        thresholds = calibrate_ptq_thresholds(
            fp_model,
            calib_loader,
            resolved_device,
            max_batches=calib_batches,
        )

    ptq_model = apply_1bit_ptq(fp_model, channel_thresholds=thresholds).to(resolved_device).eval()
    ptq_params = count_parameters(ptq_model)
    test_fp32 = evaluate_model(ptq_model, test_loader, resolved_device, fp16=False)

    metrics = {
        "mode": "ptq",
        "source_checkpoint_path": str(checkpoint_path),
        "source_checkpoint_sha256": _file_sha256(checkpoint_path),
        "source_fp32": source_fp32,
        "calibrated_thresholds": thresholds is not None,
        "params": {"total": total_params, "trainable": ptq_params["trainable"]},
        "total_train_time_sec": 0.0,
        "test_fp32": test_fp32,
        "device": str(resolved_device),
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)

    return metrics
