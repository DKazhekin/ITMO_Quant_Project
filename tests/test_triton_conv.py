"""GPU correctness tests for the Triton W1A1 implicit-GEMM 3x3 convolution kernel."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from itmo_quant.models import BinaryConv2d, sign_binary
from itmo_quant.triton_kernels import (
    bin_conv_implicit_gemm,
    binary_conv2d_triton,
    pack_activations_triton,
    pack_binary_weights,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")


def _reference_binary_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    stride: int,
    padding: int,
    *,
    bn_scale: torch.Tensor | None = None,
    bn_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact float64 integer binary convolution with float32 epilogue and single output cast."""
    x_bin = sign_binary(x.float() - beta.float().view(1, -1, 1, 1))
    w_bin = sign_binary(weight.float())
    dot_f64 = F.conv2d(x_bin.double(), w_bin.double(), bias=None, stride=stride, padding=padding)

    eff_scale = alpha.float()
    if bn_scale is not None:
        eff_scale = eff_scale * bn_scale.float()
    out_f32 = dot_f64.float() * eff_scale.view(1, -1, 1, 1)
    if bn_bias is not None:
        out_f32 = out_f32 + bn_bias.float().view(1, -1, 1, 1)
    if residual is not None:
        out_f32 = out_f32 + residual.float()
    return out_f32.to(dtype=out_dtype)


@pytest.mark.parametrize(
    ("c_in", "c_out", "h", "w", "stride"),
    [
        (64, 64, 32, 32, 1),
        (64, 128, 32, 32, 2),
        (128, 128, 16, 16, 1),
        (128, 256, 16, 16, 2),
        (256, 256, 8, 8, 1),
        (256, 512, 8, 8, 2),
        (512, 512, 4, 4, 1),
        (64, 64, 64, 64, 1),
        (64, 128, 64, 64, 2),
    ],
)
@pytest.mark.parametrize("transpose_weights", [False, True])
def test_bin_conv_implicit_gemm_matches_exact_reference_all_stages(
    c_in: int,
    c_out: int,
    h: int,
    w: int,
    stride: int,
    transpose_weights: bool,
) -> None:
    torch.manual_seed(1000 + c_in + c_out + h + stride)
    device = torch.device("cuda")
    batch = 4

    x = torch.randn(batch, c_in, h, w, device=device, dtype=torch.float32)
    weight = torch.randn(c_out, c_in, 3, 3, device=device, dtype=torch.float32)
    beta = torch.randn(c_in, device=device, dtype=torch.float32) * 0.4
    alpha = weight.abs().mean(dim=(1, 2, 3))

    w_packed = pack_binary_weights(weight)
    w_arg = w_packed.t().contiguous().t() if transpose_weights else w_packed

    out_f32 = binary_conv2d_triton(
        x,
        w_arg,
        beta,
        alpha,
        stride=stride,
        padding=1,
        out_dtype=torch.float32,
    )
    expected_f32 = _reference_binary_conv(
        x,
        weight,
        beta,
        alpha,
        stride=stride,
        padding=1,
        out_dtype=torch.float32,
    )

    assert out_f32.shape == expected_f32.shape
    assert out_f32.dtype == torch.float32
    max_err_f32 = (out_f32 - expected_f32).abs().max().item()
    assert max_err_f32 <= 1e-6, f"fp32 max_abs_err={max_err_f32}"

    # Verify border pixels explicitly (top/bottom rows and left/right columns).
    border_err = max(
        (out_f32[:, :, 0, :] - expected_f32[:, :, 0, :]).abs().max().item(),
        (out_f32[:, :, -1, :] - expected_f32[:, :, -1, :]).abs().max().item(),
        (out_f32[:, :, :, 0] - expected_f32[:, :, :, 0]).abs().max().item(),
        (out_f32[:, :, :, -1] - expected_f32[:, :, :, -1]).abs().max().item(),
    )
    assert border_err <= 1e-6

    # Verify exact float16 equality under identical single-cast rounding.
    x_fp16 = x.half()
    beta_fp16 = beta.half()
    alpha_fp16 = alpha.half()
    out_fp16 = binary_conv2d_triton(
        x_fp16,
        w_arg,
        beta_fp16,
        alpha_fp16,
        stride=stride,
        padding=1,
        out_dtype=torch.float16,
    )
    expected_fp16 = _reference_binary_conv(
        x_fp16,
        weight,
        beta_fp16,
        alpha_fp16,
        stride=stride,
        padding=1,
        out_dtype=torch.float16,
    )
    assert torch.equal(out_fp16, expected_fp16)


@pytest.mark.parametrize("transpose_weights", [False, True])
def test_bin_conv_non_tile_aligned_channels_and_noncontiguous_residual(
    transpose_weights: bool,
) -> None:
    """Exercise C_in=96 (3 words), C_out=37, stride=2, M=15, and non-contiguous residuals."""
    torch.manual_seed(777)
    device = torch.device("cuda")
    # Input (1, 96, 6, 10) with stride=2, padding=1 -> output (1, 37, 3, 5), M = 15.
    n, c_in, c_out, h, w, stride, padding = 1, 96, 37, 6, 10, 2, 1

    x = torch.randn(n, c_in, h, w, device=device, dtype=torch.float16)
    weight = torch.randn(c_out, c_in, 3, 3, device=device, dtype=torch.float32)
    beta = torch.randn(c_in, device=device, dtype=torch.float16) * 0.3
    alpha = weight.abs().mean(dim=(1, 2, 3)).half()
    bn_scale = torch.empty(c_out, device=device, dtype=torch.float16).uniform_(0.5, 1.5)
    bn_bias = torch.empty(c_out, device=device, dtype=torch.float16).uniform_(-0.3, 0.3)

    # Create a non-contiguous sliced/strided residual tensor of shape (1, 37, 3, 5).
    res_backing = torch.randn(2, c_out + 5, 6, 10, device=device, dtype=torch.float16)
    residual = res_backing[:1, 2 : 2 + c_out, ::2, 1::2]
    assert residual.shape == (1, 37, 3, 5)
    assert not residual.is_contiguous()

    w_packed = pack_binary_weights(weight)
    w_arg = w_packed.t().contiguous().t() if transpose_weights else w_packed

    out_f32 = binary_conv2d_triton(
        x,
        w_arg,
        beta,
        alpha,
        stride=stride,
        padding=padding,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=residual,
        out_dtype=torch.float32,
    )
    expected_f32 = _reference_binary_conv(
        x,
        weight,
        beta,
        alpha,
        stride=stride,
        padding=padding,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=residual,
        out_dtype=torch.float32,
    )
    assert out_f32.shape == (1, 37, 3, 5)
    assert (out_f32 - expected_f32).abs().max().item() <= 1e-5

    # Also test channels-last non-contiguous residual with float16 output.
    res_nhwc = residual.contiguous().to(memory_format=torch.channels_last)
    assert not res_nhwc.is_contiguous()
    out_fp16 = binary_conv2d_triton(
        x,
        w_arg,
        beta,
        alpha,
        stride=stride,
        padding=padding,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=res_nhwc,
        out_dtype=torch.float16,
    )
    expected_fp16 = expected_f32.half()
    assert (out_fp16.float() - expected_fp16.float()).abs().max().item() <= 1e-3


@pytest.mark.parametrize("batch_size", [1, 8, 32])
@pytest.mark.parametrize("padding", [0, 1])
def test_bin_conv_batch_sizes_and_padding_semantics(batch_size: int, padding: int) -> None:
    torch.manual_seed(2025 + batch_size + padding)
    device = torch.device("cuda")
    c_in, c_out, h, w = 64, 128, 9, 11

    # Use all-+1 activations and all-+1 weights so exact tap counts are immediately observable:
    # interior pixel -> 9 * C_in, edge -> 6 * C_in, corner -> 4 * C_in (with padding=1).
    x = torch.ones(batch_size, c_in, h, w, device=device, dtype=torch.float32)
    weight = torch.ones(c_out, c_in, 3, 3, device=device, dtype=torch.float32)
    beta = torch.zeros(c_in, device=device, dtype=torch.float32)
    alpha = torch.ones(c_out, device=device, dtype=torch.float32)

    x_packed = pack_activations_triton(x, beta)
    w_packed = pack_binary_weights(weight)
    out = bin_conv_implicit_gemm(
        x_packed,
        w_packed,
        alpha,
        stride=1,
        padding=padding,
        out_dtype=torch.float32,
    )
    expected = _reference_binary_conv(
        x,
        weight,
        beta,
        alpha,
        stride=1,
        padding=padding,
        out_dtype=torch.float32,
    )
    assert torch.equal(out, expected)

    if padding == 1:
        assert out[0, 0, 0, 0].item() == 4.0 * c_in
        assert out[0, 0, 0, 1].item() == 6.0 * c_in
        assert out[0, 0, 1, 1].item() == 9.0 * c_in
    else:
        assert torch.all(out == 9.0 * c_in)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("with_residual", [False, True])
def test_bin_conv_fused_bn_and_residual_matches_binary_conv2d_module(
    stride: int,
    with_residual: bool,
) -> None:
    torch.manual_seed(404 + stride + int(with_residual))
    device = torch.device("cuda")
    c_in, c_out, h, w = 128, 256, 16, 16

    conv = BinaryConv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1).to(device).eval()
    bn = nn.BatchNorm2d(c_out).to(device).eval()
    with torch.no_grad():
        conv.rsign.beta.uniform_(-0.5, 0.5)
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.uniform_(-0.3, 0.3)
        bn.running_mean.uniform_(-0.5, 0.5)
        bn.running_var.uniform_(0.5, 2.0)

    x = torch.randn(4, c_in, h, w, device=device, dtype=torch.float32)
    h_out, w_out = h // stride, w // stride
    residual = (
        torch.randn(4, c_out, h_out, w_out, device=device, dtype=torch.float32)
        if with_residual
        else None
    )

    exported = conv.export_binary_params()
    w_packed = pack_binary_weights(exported["w_bits"])
    bn_scale = (
        bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    ).float()
    bn_bias = (bn.bias.detach().double() - bn.running_mean.detach().double() * bn_scale.double()).float()

    expected_exact = _reference_binary_conv(
        x,
        conv.weight.detach(),
        exported["rsign_beta"],
        exported["alpha"],
        stride=stride,
        padding=1,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=residual,
        out_dtype=torch.float32,
    )

    out = binary_conv2d_triton(
        x,
        w_packed.t().contiguous().t(),
        exported["rsign_beta"],
        exported["alpha"],
        stride=stride,
        padding=1,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=residual,
        out_dtype=torch.float32,
    )
    max_err = (out - expected_exact).abs().max().item()
    assert max_err <= 1e-5, f"fused BN+residual max_abs_err={max_err}"
