"""Smoke tests verifying PyTorch CUDA and Triton kernel compilation."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
def test_cuda_and_triton_popcount_smoke() -> None:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _xor_popc_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        a = tl.load(a_ptr + offsets, mask=mask, other=0)
        b = tl.load(b_ptr + offsets, mask=mask, other=0)
        x = (a ^ b).to(tl.int32, bitcast=True)
        cnt = libdevice.popc(x)
        tl.store(out_ptr + offsets, cnt, mask=mask)

    n = 1024
    # Use full-range uint32 tensors (including bit 31) to verify bitwise XOR + libdevice.popc on sm_120.
    a = torch.randint(0, 2**32, (n,), device="cuda", dtype=torch.int64).to(torch.uint32)
    b = torch.randint(0, 2**32, (n,), device="cuda", dtype=torch.int64).to(torch.uint32)
    out = torch.empty((n,), device="cuda", dtype=torch.int32)

    grid = (triton.cdiv(n, 256),)
    _xor_popc_kernel[grid](a, b, out, n, BLOCK_SIZE=256)
    torch.cuda.synchronize()

    expected = torch.tensor(
        [int(x).bit_count() for x in (a.cpu().to(torch.int64) ^ b.cpu().to(torch.int64)).tolist()],
        dtype=torch.int32,
    )
    assert torch.equal(out.cpu(), expected)
