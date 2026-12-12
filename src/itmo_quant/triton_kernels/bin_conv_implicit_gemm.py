"""Triton W1A1 3x3 convolution via implicit GEMM using bitwise XOR + popcount.

No intermediate ``im2col`` buffer is materialized: input coordinates are decoded
on the fly from flattened output spatial indices ``m = (n, oh, ow)``, and out-of-
bounds zero-padded taps are tracked with ``valid_taps`` so that:

    dot = valid_taps * C_in - 2 * sum_{valid taps, words} popc(a_word ^ w_word)

matches ``F.conv2d(sign_binary(x - beta), sign_binary(w), padding=padding)``
exactly, including border pixels where padding contributes 0.0 rather than -1.0.
"""

from __future__ import annotations

import torch

from .bitpack import pack_activations_triton

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

__all__ = [
    "bin_conv_implicit_gemm",
    "binary_conv2d_triton",
]


if _TRITON_AVAILABLE:

    def _get_autotune_configs() -> list[triton.Config]:
        return [
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        ]

    @triton.autotune(
        configs=_get_autotune_configs(),
        key=[
            "M",
            "C_IN",
            "C_OUT",
            "H_OUT",
            "W_OUT",
            "STRIDE",
            "PADDING",
            "W_CO_CONTIGUOUS",
            "HAS_BIAS",
            "HAS_RESIDUAL",
        ],
    )
    @triton.jit
    def _bin_conv_implicit_gemm_kernel(
        x_ptr,
        w_ptr,
        scale_ptr,
        bias_ptr,
        res_ptr,
        out_ptr,
        M,
        H,
        W,
        H_OUT,
        W_OUT,
        stride_w_co,
        stride_w_k,
        stride_rn,
        stride_rc,
        stride_rh,
        stride_rw,
        C_IN: tl.constexpr,
        C_OUT: tl.constexpr,
        C_WORDS: tl.constexpr,
        STRIDE: tl.constexpr,
        PADDING: tl.constexpr,
        W_CO_CONTIGUOUS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Promote all runtime dimensions and strides to int64 before multiplying
        # (adding to zero64 handles Triton value-1 specialization cleanly).
        zero64 = tl.zeros((), dtype=tl.int64)
        m_total = zero64 + M
        h64 = zero64 + H
        w64 = zero64 + W
        h_out64 = zero64 + H_OUT
        w_out64 = zero64 + W_OUT
        c_out64 = zero64 + C_OUT
        c_words64 = zero64 + C_WORDS
        stride_w_co64 = zero64 + stride_w_co
        stride_w_k64 = zero64 + stride_w_k
        stride_rn64 = zero64 + stride_rn
        stride_rc64 = zero64 + stride_rc
        stride_rh64 = zero64 + stride_rh
        stride_rw64 = zero64 + stride_rw

        pid = tl.program_id(axis=0).to(tl.int64)
        num_pid_m = (m_total + (BLOCK_M - 1)) // BLOCK_M
        num_pid_n = (c_out64 + (BLOCK_N - 1)) // BLOCK_N
        group_size_m64 = zero64 + GROUP_SIZE_M
        num_pid_in_group = group_size_m64 * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_size_m64
        group_size_m = tl.minimum(num_pid_m - first_pid_m, group_size_m64)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = m_offs < m_total
        n_mask = n_offs < c_out64

        hw_out = h_out64 * w_out64
        batch_idx = m_offs // hw_out
        rem = m_offs % hw_out
        oh = rem // w_out64
        ow = rem % w_out64

        popc_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        valid_taps = tl.zeros((BLOCK_M,), dtype=tl.int32)

        for kh in tl.static_range(3):
            ih = oh * STRIDE + (kh - PADDING)
            h_valid = (ih >= 0) & (ih < h64)
            for kw in tl.static_range(3):
                iw = ow * STRIDE + (kw - PADDING)
                in_bounds = m_mask & h_valid & (iw >= 0) & (iw < w64)
                valid_taps += in_bounds.to(tl.int32)

                tap_idx = kh * 3 + kw
                a_row_base = ((batch_idx * h64 + ih) * w64 + iw) * c_words64

                for cw in range(C_WORDS):
                    cw64 = zero64 + cw
                    a_w = tl.load(x_ptr + a_row_base + cw64, mask=in_bounds, other=0)
                    k_idx64 = zero64 + tap_idx * C_WORDS + cw64
                    if W_CO_CONTIGUOUS:
                        w_w = tl.load(w_ptr + k_idx64 * stride_w_k64 + n_offs, mask=n_mask, other=0)
                    else:
                        w_w = tl.load(
                            w_ptr + n_offs * stride_w_co64 + k_idx64 * stride_w_k64,
                            mask=n_mask,
                            other=0,
                        )
                    # libdevice.popc requires signed int32/int64; bitcast preserves all 32 bits.
                    xored = (a_w[:, None] ^ w_w[None, :]).to(tl.int32, bitcast=True)
                    cnt = libdevice.popc(xored)
                    popc_acc += tl.where(in_bounds[:, None], cnt, 0)

        dot = valid_taps[:, None] * C_IN - 2 * popc_acc

        scale = tl.load(scale_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        acc = dot.to(tl.float32) * scale[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        out_offsets = (
            ((batch_idx[:, None] * c_out64 + n_offs[None, :]) * h_out64 + oh[:, None]) * w_out64
            + ow[:, None]
        )
        out_mask = m_mask[:, None] & n_mask[None, :]

        if HAS_RESIDUAL:
            res_offsets = (
                batch_idx[:, None] * stride_rn64
                + n_offs[None, :] * stride_rc64
                + oh[:, None] * stride_rh64
                + ow[:, None] * stride_rw64
            )
            res = tl.load(res_ptr + res_offsets, mask=out_mask, other=0.0).to(tl.float32)
            acc = acc + res

        tl.store(out_ptr + out_offsets, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def bin_conv_implicit_gemm(
    x_packed: torch.Tensor,
    w_packed: torch.Tensor,
    alpha: torch.Tensor | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
    bn_scale: torch.Tensor | None = None,
    bn_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    eff_scale: torch.Tensor | None = None,
    eff_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a 3x3 W1A1 binary convolution on pre-packed ``uint32`` tensors.

    Args:
        x_packed: CUDA ``uint32`` tensor of shape ``[N, H, W, C_words]``.
        w_packed: CUDA ``uint32`` tensor of shape ``[C_out, 9 * C_words]``. May
            have either standard row-major layout or transposed column-major
            strides (``w_t.t()`` with ``stride(0) == 1`` for coalesced loads).
        alpha: Optional per-output-channel scale ``[C_out]``. Required unless
            ``eff_scale`` is supplied directly.
        stride: Convolution spatial stride (positive integer).
        padding: Convolution zero-padding (non-negative integer).
        bn_scale: Optional folded BatchNorm multiplier ``[C_out]``.
        bn_bias: Optional folded BatchNorm additive bias ``[C_out]``.
        residual: Optional real-valued NCHW tensor ``[N, C_out, H_out, W_out]``
            fused into the float32 epilogue before output conversion.
        out_dtype: Output tensor dtype (defaults to ``alpha.dtype`` or
            ``eff_scale.dtype``).
        eff_scale: Optional pre-multiplied float32 scale ``alpha * bn_scale``
            of shape ``[C_out]`` to avoid per-call epilogue tensor allocation.
        eff_bias: Optional pre-converted float32 bias ``bn_bias`` of shape
            ``[C_out]``.

    Returns:
        Contiguous NCHW tensor of shape ``[N, C_out, H_out, W_out]``.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; bin_conv_implicit_gemm requires Triton + CUDA")
    if not x_packed.is_cuda or not w_packed.is_cuda:
        raise ValueError("bin_conv_implicit_gemm requires CUDA tensors")
    if x_packed.device != w_packed.device:
        raise ValueError("x_packed and w_packed must reside on the same CUDA device")
    if x_packed.dtype != torch.uint32 or w_packed.dtype != torch.uint32:
        raise TypeError(
            f"expected uint32 packed inputs, got x={x_packed.dtype}, w={w_packed.dtype}"
        )
    if x_packed.ndim != 4:
        raise ValueError(f"expected 4D x_packed [N, H, W, C_words], got {tuple(x_packed.shape)}")
    if w_packed.ndim != 2:
        raise ValueError(f"expected 2D w_packed [C_out, 9*C_words], got {tuple(w_packed.shape)}")
    if stride <= 0 or padding < 0:
        raise ValueError(f"invalid stride={stride} or padding={padding}")

    x_contig = x_packed.contiguous()
    n, h, w, c_words = x_contig.shape
    if c_words <= 0:
        raise ValueError(f"C_words must be positive, got {c_words}")
    c_in = c_words * 32
    c_out, k_words = w_packed.shape
    if k_words != 9 * c_words:
        raise ValueError(f"w_packed width {k_words} does not match 9 * C_words = {9 * c_words}")

    h_out = (h + 2 * padding - 3) // stride + 1
    w_out = (w + 2 * padding - 3) // stride + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            f"non-positive output spatial dimensions ({h_out}, {w_out}) for input ({h}, {w}), "
            f"stride={stride}, padding={padding}"
        )

    device = x_contig.device

    if eff_scale is None:
        if alpha is None:
            raise ValueError("either alpha or eff_scale must be provided")
        if alpha.ndim != 1 or alpha.shape[0] != c_out:
            raise ValueError(f"expected 1D alpha of shape ({c_out},), got {tuple(alpha.shape)}")
        scale_f32 = alpha.to(device=device, dtype=torch.float32)
        if bn_scale is not None:
            if bn_scale.ndim != 1 or bn_scale.shape[0] != c_out:
                raise ValueError(
                    f"expected 1D bn_scale of shape ({c_out},), got {tuple(bn_scale.shape)}"
                )
            scale_f32 = scale_f32 * bn_scale.to(device=device, dtype=torch.float32)
        scale_tensor = scale_f32.contiguous()
        resolved_out_dtype = alpha.dtype if out_dtype is None else out_dtype
    else:
        if eff_scale.ndim != 1 or eff_scale.shape[0] != c_out:
            raise ValueError(
                f"expected 1D eff_scale of shape ({c_out},), got {tuple(eff_scale.shape)}"
            )
        scale_tensor = eff_scale.to(device=device).contiguous()
        resolved_out_dtype = (
            alpha.dtype
            if (out_dtype is None and alpha is not None)
            else (out_dtype or eff_scale.dtype)
        )

    has_bias = eff_bias is not None or bn_bias is not None
    if eff_bias is not None:
        if eff_bias.ndim != 1 or eff_bias.shape[0] != c_out:
            raise ValueError(
                f"expected 1D eff_bias of shape ({c_out},), got {tuple(eff_bias.shape)}"
            )
        bias_tensor = eff_bias.to(device=device).contiguous()
    elif bn_bias is not None:
        if bn_bias.ndim != 1 or bn_bias.shape[0] != c_out:
            raise ValueError(
                f"expected 1D bn_bias of shape ({c_out},), got {tuple(bn_bias.shape)}"
            )
        bias_tensor = bn_bias.to(device=device, dtype=torch.float32).contiguous()
    else:
        bias_tensor = scale_tensor

    out = torch.empty((n, c_out, h_out, w_out), device=device, dtype=resolved_out_dtype)

    has_residual = residual is not None
    if has_residual:
        if residual.shape != out.shape:
            raise ValueError(
                f"residual shape {tuple(residual.shape)} must match output shape {tuple(out.shape)}"
            )
        if residual.device != device:
            raise ValueError(f"residual device {residual.device} must match {device}")
        res_tensor = residual
        stride_rn, stride_rc, stride_rh, stride_rw = residual.stride()
    else:
        res_tensor = out
        stride_rn = stride_rc = stride_rh = stride_rw = 0

    m = n * h_out * w_out
    if m == 0 or c_out == 0:
        return out

    stride_w_co, stride_w_k = w_packed.stride()
    w_co_contiguous = stride_w_co == 1

    def _grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(c_out, meta["BLOCK_N"]),)

    with torch.cuda.device(device):
        _bin_conv_implicit_gemm_kernel[_grid](
            x_contig,
            w_packed,
            scale_tensor,
            bias_tensor,
            res_tensor,
            out,
            m,
            h,
            w,
            h_out,
            w_out,
            stride_w_co,
            stride_w_k,
            stride_rn,
            stride_rc,
            stride_rh,
            stride_rw,
            C_IN=c_in,
            C_OUT=c_out,
            C_WORDS=c_words,
            STRIDE=stride,
            PADDING=padding,
            W_CO_CONTIGUOUS=w_co_contiguous,
            HAS_BIAS=has_bias,
            HAS_RESIDUAL=has_residual,
            GROUP_SIZE_M=8,
        )
    return out


def binary_conv2d_triton(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    rsign_beta: torch.Tensor | None,
    alpha: torch.Tensor | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
    bn_scale: torch.Tensor | None = None,
    bn_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    eff_scale: torch.Tensor | None = None,
    eff_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack real-valued activations with RSign thresholds and run W1A1 implicit GEMM."""
    x_packed = pack_activations_triton(x, rsign_beta)
    resolved_out_dtype = x.dtype if out_dtype is None else out_dtype
    return bin_conv_implicit_gemm(
        x_packed,
        w_packed,
        alpha,
        stride=stride,
        padding=padding,
        bn_scale=bn_scale,
        bn_bias=bn_bias,
        residual=residual,
        out_dtype=resolved_out_dtype,
        eff_scale=eff_scale,
        eff_bias=eff_bias,
    )
