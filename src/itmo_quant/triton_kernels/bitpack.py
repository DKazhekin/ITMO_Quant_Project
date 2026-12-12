"""LSB-first uint32 bit-packing utilities for W1A1 weights and activations.

All packing functions follow the repository's strict binarization convention:
- Activations: bit 1 iff ``(x - beta[c]) >= 0`` (+1), bit 0 otherwise (-1).
- Weights: bit 1 iff ``w >= 0`` (+1), bit 0 iff ``w < 0`` (-1).
- Channel packing: 32 consecutive channels per ``uint32`` word, LSB-first
  (channel ``cw * 32 + b`` occupies bit ``b`` for ``b in 0..31``).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

__all__ = [
    "pack_activations_ref",
    "pack_activations_triton",
    "pack_binary_weights",
    "unpack_activations",
    "unpack_binary_weights",
]


def _validate_channel_divisibility(channels: int, name: str = "C") -> int:
    if channels <= 0 or channels % 32 != 0:
        raise ValueError(f"{name} must be a positive multiple of 32, got {channels}")
    return channels // 32


def pack_binary_weights(weight: torch.Tensor) -> torch.Tensor:
    """Pack binary convolution weights into contiguous ``uint32`` words.

    Args:
        weight: Float tensor of shape ``[C_out, C_in, K, K]`` (or boolean bit
            tensor of the same shape) with ``C_in % 32 == 0``.

    Returns:
        Contiguous ``torch.uint32`` tensor of shape ``[C_out, (C_in * K * K) // 32]``.
        For each spatial tap ``t = kh * K + kw``, its ``C_words = C_in // 32``
        words occupy slice ``[:, t * C_words : (t + 1) * C_words]``.
    """
    if weight.ndim != 4:
        raise ValueError(
            f"expected 4D weight tensor [C_out, C_in, K, K], got shape {tuple(weight.shape)}"
        )
    c_out, c_in, kh, kw = weight.shape
    if kh != kw or kh <= 0:
        raise ValueError(f"expected square positive kernel dimensions, got ({kh}, {kw})")
    c_words = _validate_channel_divisibility(c_in, "C_in")

    bits = weight if weight.dtype == torch.bool else (weight >= 0)
    shifts = torch.arange(32, device=weight.device, dtype=torch.int64)
    bits_i64 = bits.permute(0, 2, 3, 1).reshape(c_out, kh * kw, c_words, 32).to(torch.int64)
    packed = (bits_i64 << shifts).sum(dim=-1)
    return packed.reshape(c_out, kh * kw * c_words).to(torch.uint32).contiguous()


def unpack_binary_weights(
    w_packed: torch.Tensor,
    c_in: int,
    kernel_size: int = 3,
) -> torch.Tensor:
    """Unpack ``uint32`` binary weights back to ``{-1.0, +1.0}`` float32 tensors."""
    if w_packed.ndim != 2:
        raise ValueError(f"expected 2D packed weights, got shape {tuple(w_packed.shape)}")
    if w_packed.dtype != torch.uint32:
        raise TypeError(f"expected torch.uint32 packed weights, got {w_packed.dtype}")
    if kernel_size <= 0:
        raise ValueError(f"kernel_size must be positive, got {kernel_size}")
    c_words = _validate_channel_divisibility(c_in, "c_in")
    k2 = kernel_size * kernel_size
    expected_cols = k2 * c_words
    if w_packed.shape[1] != expected_cols:
        raise ValueError(
            f"packed weight width {w_packed.shape[1]} does not match "
            f"(c_in * kernel_size^2) // 32 = {expected_cols}"
        )

    c_out = w_packed.shape[0]
    shifts = torch.arange(32, device=w_packed.device, dtype=torch.int64)
    words = w_packed.to(torch.int64).reshape(c_out, k2, c_words, 1)
    bits = ((words >> shifts) & 1).reshape(c_out, kernel_size, kernel_size, c_in)
    bits = bits.permute(0, 3, 1, 2).contiguous()
    return torch.where(bits.bool(), 1.0, -1.0).to(torch.float32)


def pack_activations_ref(
    x: torch.Tensor,
    beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference PyTorch activation bit-packer into NHWC-word ``uint32`` layout.

    Args:
        x: Activation tensor of shape ``[N, C, H, W]`` with ``C % 32 == 0``.
        beta: Optional per-channel RSign threshold tensor of shape ``[C]``.
            When omitted, zero threshold (``x >= 0``) is used.

    Returns:
        Contiguous ``torch.uint32`` tensor of shape ``[N, H, W, C // 32]``.
    """
    if x.ndim != 4:
        raise ValueError(f"expected 4D activation tensor [N, C, H, W], got shape {tuple(x.shape)}")
    n, c, h, w = x.shape
    c_words = _validate_channel_divisibility(c, "C")

    if beta is not None:
        if beta.ndim != 1 or beta.shape[0] != c:
            raise ValueError(f"expected 1D beta of shape ({c},), got {tuple(beta.shape)}")
        bits = (
            x.to(torch.float32) - beta.to(device=x.device, dtype=torch.float32).view(1, c, 1, 1)
        ) >= 0.0
    else:
        bits = x.to(torch.float32) >= 0.0

    shifts = torch.arange(32, device=x.device, dtype=torch.int64)
    bits_i64 = bits.permute(0, 2, 3, 1).reshape(n, h, w, c_words, 32).to(torch.int64)
    packed = (bits_i64 << shifts).sum(dim=-1)
    return packed.to(torch.uint32).contiguous()


def unpack_activations(x_packed: torch.Tensor) -> torch.Tensor:
    """Unpack NHWC-word ``uint32`` activations back to ``{-1.0, +1.0}`` NCHW float32."""
    if x_packed.ndim != 4:
        raise ValueError(
            f"expected 4D packed activations [N, H, W, C_words], got {tuple(x_packed.shape)}"
        )
    if x_packed.dtype != torch.uint32:
        raise TypeError(f"expected torch.uint32 packed activations, got {x_packed.dtype}")
    n, h, w, c_words = x_packed.shape
    shifts = torch.arange(32, device=x_packed.device, dtype=torch.int64)
    words = x_packed.to(torch.int64).unsqueeze(-1)
    bits = ((words >> shifts) & 1).reshape(n, h, w, c_words * 32)
    bits = bits.permute(0, 3, 1, 2).contiguous()
    return torch.where(bits.bool(), 1.0, -1.0).to(torch.float32)


if _TRITON_AVAILABLE:

    @triton.jit
    def _pack_activations_kernel(
        x_ptr,
        beta_ptr,
        out_ptr,
        M,
        H,
        W,
        stride_xn,
        stride_xc,
        stride_xh,
        stride_xw,
        C_WORDS: tl.constexpr,
        HAS_BETA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        # Promote all dimension and stride scalars via zero64 so value-1 specialized
        # arguments and large runtime dimensions both use safe 64-bit arithmetic.
        zero64 = tl.zeros((), dtype=tl.int64)
        m_total = zero64 + M
        h64 = zero64 + H
        w64 = zero64 + W
        stride_xn64 = zero64 + stride_xn
        stride_xc64 = zero64 + stride_xc
        stride_xh64 = zero64 + stride_xh
        stride_xw64 = zero64 + stride_xw
        c_words64 = zero64 + C_WORDS

        pid = tl.program_id(axis=0).to(tl.int64)
        num_pid_m = (m_total + (BLOCK_M - 1)) // BLOCK_M
        pid_cw = pid // num_pid_m
        pid_m = pid % num_pid_m

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < m_total

        hw = h64 * w64
        n = m_offs // hw
        rem = m_offs % hw
        h = rem // w64
        w = rem % w64

        bit_offs = tl.arange(0, 32)
        c_offs = pid_cw * 32 + bit_offs.to(tl.int64)

        x_ptrs = (
            x_ptr
            + n[:, None] * stride_xn64
            + c_offs[None, :] * stride_xc64
            + h[:, None] * stride_xh64
            + w[:, None] * stride_xw64
        )
        x_vals = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        if HAS_BETA:
            beta_vals = tl.load(beta_ptr + c_offs).to(tl.float32)
            cond = (x_vals - beta_vals[None, :]) >= 0.0
        else:
            cond = x_vals >= 0.0

        # Unsigned shift avoids signed shift overflow at bit 31; summing disjoint
        # powers of two in int32 cannot overflow in any reduction order.
        bit_masks = (
            tl.full((32,), 1, dtype=tl.uint32) << bit_offs.to(tl.uint32)
        ).to(tl.int32, bitcast=True)
        packed_i32 = tl.sum(tl.where(cond, bit_masks[None, :], 0), axis=1)
        packed_u32 = packed_i32.to(tl.uint32, bitcast=True)

        out_ptrs = out_ptr + m_offs * c_words64 + pid_cw
        tl.store(out_ptrs, packed_u32, mask=m_mask)


def pack_activations_triton(
    x: torch.Tensor,
    beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack CUDA activations ``[N, C, H, W]`` into NHWC-word ``uint32`` using Triton.

    Args:
        x: CUDA tensor of shape ``[N, C, H, W]`` (float16, bfloat16, or float32)
            with ``C % 32 == 0``.
        beta: Optional per-channel RSign threshold tensor of shape ``[C]`` on
            the same CUDA device.

    Returns:
        Contiguous ``torch.uint32`` tensor of shape ``[N, H, W, C // 32]``.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; pack_activations_triton requires Triton + CUDA")
    if not x.is_cuda:
        raise ValueError("pack_activations_triton requires a CUDA input tensor")
    if x.ndim != 4:
        raise ValueError(f"expected 4D activation tensor [N, C, H, W], got shape {tuple(x.shape)}")

    n, c, h, w = x.shape
    c_words = _validate_channel_divisibility(c, "C")

    has_beta = beta is not None
    if has_beta:
        if beta.ndim != 1 or beta.shape[0] != c:
            raise ValueError(f"expected 1D beta of shape ({c},), got {tuple(beta.shape)}")
        if beta.device != x.device:
            raise ValueError(f"beta device {beta.device} must match input device {x.device}")
        beta_contig = beta.contiguous()
    else:
        beta_contig = x

    out = torch.empty((n, h, w, c_words), device=x.device, dtype=torch.uint32)
    m = n * h * w
    if m == 0:
        return out

    block_m = min(128, max(16, triton.next_power_of_2(m)))
    num_pid_m = triton.cdiv(m, block_m)
    grid = (num_pid_m * c_words,)
    with torch.cuda.device(x.device):
        _pack_activations_kernel[grid](
            x,
            beta_contig,
            out,
            m,
            h,
            w,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            C_WORDS=c_words,
            HAS_BETA=has_beta,
            BLOCK_M=block_m,
            num_warps=4,
        )
    return out
