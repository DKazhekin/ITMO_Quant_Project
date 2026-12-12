"""Unit tests for LSB-first uint32 bit-packing, packed export validation, and CLI safety."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from itmo_quant.models import BinaryCIFARResNet18, sign_binary
from itmo_quant.triton_kernels import (
    TritonBinaryResNet18,
    atomic_write_file,
    compute_packed_size_stats,
    export_binary_checkpoint,
    pack_activations_ref,
    pack_activations_triton,
    pack_binary_resnet18,
    pack_binary_weights,
    paths_refer_to_same_file,
    unpack_activations,
    unpack_binary_weights,
    validate_packed_checkpoint,
)


@pytest.mark.parametrize(
    ("c_in", "c_out"),
    [
        (64, 64),
        (64, 128),
        (128, 128),
        (128, 256),
        (256, 256),
        (256, 512),
        (512, 512),
    ],
)
def test_pack_unpack_binary_weights_roundtrip(c_in: int, c_out: int) -> None:
    gen = torch.Generator().manual_seed(100 + c_in + c_out)
    weight = torch.randn(c_out, c_in, 3, 3, generator=gen)
    # Include exact zeros to verify 0.0 -> +1.0 (bit 1) convention.
    weight[0, 0, 0, 0] = 0.0
    weight[-1, 31, 2, 2] = 0.0
    weight[0, 31, 1, 1] = -0.0

    w_packed = pack_binary_weights(weight)
    assert w_packed.dtype == torch.uint32
    assert w_packed.is_contiguous()
    assert w_packed.shape == (c_out, (c_in * 9) // 32)

    unpacked = unpack_binary_weights(w_packed, c_in=c_in, kernel_size=3)
    expected = sign_binary(weight)
    assert unpacked.dtype == torch.float32
    assert unpacked.shape == weight.shape
    assert torch.equal(unpacked, expected)

    # Boolean w_bits input must produce identical packed words.
    w_packed_from_bool = pack_binary_weights(weight >= 0)
    assert torch.equal(w_packed_from_bool, w_packed)


def test_pack_binary_weights_lsb_layout_and_extreme_bit31_patterns() -> None:
    c_in = 64
    c_out = 6
    c_words = c_in // 32
    weight = torch.full((c_out, c_in, 3, 3), -1.0, dtype=torch.float32)

    # Row 0: all +1 -> 0xFFFFFFFF for every tap and word.
    weight[0].fill_(1.0)
    # Row 1: all -1 -> 0x00000000 for every tap and word.
    weight[1].fill_(-1.0)
    # Row 2: only bit 31 set in every word -> 0x80000000.
    weight[2, 31, :, :] = 1.0
    weight[2, 63, :, :] = 1.0
    # Row 3: alternating bits (odd channels +1 -> 0xAAAAAAAA).
    weight[3, 1::2, :, :] = 1.0
    # Row 4: alternating bits (even channels +1 -> 0x55555555).
    weight[4, 0::2, :, :] = 1.0
    # Row 5: single distinct channel bit per spatial tap t = kh * 3 + kw.
    for kh in range(3):
        for kw in range(3):
            tap = kh * 3 + kw
            weight[5, tap, kh, kw] = 1.0
            weight[5, 32 + tap + 10, kh, kw] = 1.0

    packed = pack_binary_weights(weight).to(torch.int64)
    assert packed.shape == (c_out, 9 * c_words)

    assert torch.all(packed[0] == 0xFFFFFFFF)
    assert torch.all(packed[1] == 0x00000000)
    assert torch.all(packed[2] == 0x80000000)
    assert torch.all(packed[3] == 0xAAAAAAAA)
    assert torch.all(packed[4] == 0x55555555)

    for tap in range(9):
        assert packed[5, tap * c_words + 0].item() == (1 << tap)
        assert packed[5, tap * c_words + 1].item() == (1 << (tap + 10))


def test_pack_binary_weights_validation() -> None:
    with pytest.raises(ValueError, match="multiple of 32"):
        pack_binary_weights(torch.randn(8, 30, 3, 3))
    with pytest.raises(ValueError, match="4D"):
        pack_binary_weights(torch.randn(8, 64, 9))
    with pytest.raises(ValueError, match="square"):
        pack_binary_weights(torch.randn(8, 64, 3, 5))


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 32, 1, 1), torch.float16),
        ((1, 32, 1, 1), torch.bfloat16),
        ((1, 64, 4, 4), torch.float32),
        ((3, 64, 7, 11), torch.float16),
        ((2, 128, 16, 16), torch.bfloat16),
        ((2, 256, 8, 8), torch.float16),
        ((2, 512, 4, 4), torch.float32),
    ],
)
def test_pack_unpack_activations_ref_roundtrip(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
) -> None:
    n, c, h, w = shape
    gen = torch.Generator().manual_seed(200 + c + h)
    x = torch.randn(shape, generator=gen).to(dtype)
    beta = (torch.randn(c, generator=gen) * 0.5).to(dtype)
    # Force exact boundary hits x == beta (must map to +1 / bit 1).
    x[0, :, 0, 0] = beta
    if w > 1:
        x[0, 31, 0, 1] = beta[31]

    packed = pack_activations_ref(x, beta)
    assert packed.dtype == torch.uint32
    assert packed.is_contiguous()
    assert packed.shape == (n, h, w, c // 32)

    unpacked = unpack_activations(packed)
    expected = sign_binary(x.float() - beta.float().view(1, c, 1, 1))
    assert torch.equal(unpacked, expected)
    assert torch.all(unpacked[0, :, 0, 0] == 1.0)
    if w > 1:
        assert unpacked[0, 31, 0, 1].item() == 1.0


def test_pack_activations_ref_inf_minus_inf_matches_rsign() -> None:
    x = torch.zeros(1, 32, 1, 1, dtype=torch.float32)
    beta = torch.zeros(32, dtype=torch.float32)
    x[0, 0, 0, 0] = float("inf")
    beta[0] = float("inf")
    x[0, 1, 0, 0] = float("-inf")
    beta[1] = float("-inf")
    x[0, 2, 0, 0] = float("inf")
    beta[2] = 0.0

    packed = pack_activations_ref(x, beta)
    unpacked = unpack_activations(packed)
    expected = sign_binary(x - beta.view(1, 32, 1, 1))
    assert torch.equal(unpacked, expected)
    assert unpacked[0, 0, 0, 0].item() == -1.0
    assert unpacked[0, 1, 0, 0].item() == -1.0
    assert unpacked[0, 2, 0, 0].item() == 1.0


def test_cpu_export_binary_checkpoint_schema_and_compression(tmp_path: Path) -> None:
    for in_channels, num_classes in ((3, 100), (1, 12)):
        torch.manual_seed(7)
        model = BinaryCIFARResNet18(
            in_channels=in_channels,
            num_classes=num_classes,
            mode="trained",
        ).eval()
        qat_path = tmp_path / f"qat_{in_channels}_{num_classes}.pt"
        packed_path = tmp_path / f"packed_{in_channels}_{num_classes}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "metadata": {"mode": "trained"},
            },
            qat_path,
        )

        info = export_binary_checkpoint(qat_path, packed_path)
        stats = info["size_stats"]
        assert stats["num_binary_layers"] == 16
        assert stats["binary_conv_compression_ratio"] == pytest.approx(32.0)
        assert stats["theoretical_binary_conv_compression_ratio"] == pytest.approx(32.0)
        assert stats["measured_qat_fp32_bytes"] is not None
        assert stats["estimated_qat_fp32_bytes"] is None
        assert stats["qat_state_dict_bytes"] == stats["measured_qat_fp32_bytes"]
        assert stats["model_tensor_compression_ratio"] > 15.0
        assert stats["file_compression_ratio"] > 15.0

        est_stats = compute_packed_size_stats(info["packed_checkpoint"])
        assert est_stats["measured_qat_fp32_bytes"] is None
        assert est_stats["estimated_qat_fp32_bytes"] is not None
        assert est_stats["estimated_qat_fp32_bytes"] > est_stats["total_model_packed_bytes"]

        reloaded = torch.load(packed_path, map_location="cpu", weights_only=True)
        validate_packed_checkpoint(reloaded)

        # Verify strictly uint32 for packed weights and float16 for all other tensors.
        w_packed_shapes: list[tuple[int, ...]] = []
        for stage in reloaded["stages"]:
            for block in stage:
                for conv_key in ("conv1", "conv2"):
                    conv_dict = block[conv_key]
                    assert conv_dict["w_packed"].dtype == torch.uint32
                    w_packed_shapes.append(tuple(conv_dict["w_packed"].shape))
                    for fp16_key in ("rsign_beta", "alpha", "bn_scale", "bn_bias"):
                        assert conv_dict[fp16_key].dtype == torch.float16
                if block["downsample"] is not None:
                    assert block["downsample"]["weight"].dtype == torch.float16
                    assert block["downsample"]["bias"].dtype == torch.float16

        assert reloaded["stem"]["weight"].dtype == torch.float16
        assert reloaded["stem"]["bias"].dtype == torch.float16
        for head_tensor in reloaded["head"].values():
            assert head_tensor.dtype == torch.float16

        expected_shapes = [
            (64, (64 * 9) // 32),
            (64, (64 * 9) // 32),
            (64, (64 * 9) // 32),
            (64, (64 * 9) // 32),
            (128, (64 * 9) // 32),
            (128, (128 * 9) // 32),
            (128, (128 * 9) // 32),
            (128, (128 * 9) // 32),
            (256, (128 * 9) // 32),
            (256, (256 * 9) // 32),
            (256, (256 * 9) // 32),
            (256, (256 * 9) // 32),
            (512, (256 * 9) // 32),
            (512, (512 * 9) // 32),
            (512, (512 * 9) // 32),
            (512, (512 * 9) // 32),
        ]
        assert w_packed_shapes == expected_shapes


def test_pack_does_not_mutate_model_training_mode() -> None:
    model = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="random_frozen_all")
    model.train()
    before_modes = {name: mod.training for name, mod in model.named_modules()}
    assert model.training is True
    assert model.bn1.training is False
    assert model.head.training is True

    pack_binary_resnet18(model)

    after_modes = {name: mod.training for name, mod in model.named_modules()}
    assert after_modes == before_modes


def test_export_rejects_fp16_overflow_and_protects_paths(tmp_path: Path) -> None:
    model = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained").eval()
    with torch.no_grad():
        # Force float16 overflow (> 65504) in layer1.0.conv1.bn_scale.
        model.layer1[0].bn1.weight[5] = 1e6

    with pytest.raises(ValueError, match=r"layer1\.0\.conv1\.bn_scale"):
        pack_binary_resnet18(model)

    # Restore finite weights and test overwrite/input-path protection.
    with torch.no_grad():
        model.layer1[0].bn1.weight[5] = 1.0
    qat_path = tmp_path / "qat.pt"
    packed_path = tmp_path / "packed.pt"
    torch.save({"model_state_dict": model.state_dict(), "metadata": {"mode": "trained"}}, qat_path)

    # Must refuse writing packed output on top of input checkpoint even with overwrite=True.
    with pytest.raises(ValueError, match="refusing to overwrite input"):
        export_binary_checkpoint(qat_path, qat_path, overwrite=True)

    # Hardlinked alias to input checkpoint must also be detected via samefile and blocked.
    hardlink_alias = tmp_path / "qat_alias.pt"
    hardlink_alias.hardlink_to(qat_path)
    assert paths_refer_to_same_file(qat_path, hardlink_alias)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        export_binary_checkpoint(qat_path, hardlink_alias, overwrite=True)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        atomic_write_file(
            hardlink_alias,
            lambda p: p.write_text("bad", encoding="utf-8"),
            overwrite=True,
            forbidden_inputs=[qat_path],
        )

    export_binary_checkpoint(qat_path, packed_path, overwrite=False)
    with pytest.raises(FileExistsError):
        export_binary_checkpoint(qat_path, packed_path, overwrite=False)
    export_binary_checkpoint(qat_path, packed_path, overwrite=True)


def test_validate_packed_checkpoint_strict_schema() -> None:
    model = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained").eval()
    valid = pack_binary_resnet18(model)
    validate_packed_checkpoint(valid)

    bad_dtype = copy.deepcopy(valid)
    bad_dtype["stem"]["weight"] = bad_dtype["stem"]["weight"].float()
    with pytest.raises(TypeError, match="stem.weight"):
        validate_packed_checkpoint(bad_dtype)

    bad_w = copy.deepcopy(valid)
    bad_w["stages"][0][0]["conv1"]["w_packed"] = bad_w["stages"][0][0]["conv1"]["w_packed"].to(
        torch.int32
    )
    with pytest.raises(TypeError, match="w_packed"):
        validate_packed_checkpoint(bad_w)

    bad_shape = copy.deepcopy(valid)
    bad_shape["stages"][1][0]["conv1"]["w_packed"] = torch.zeros((128, 10), dtype=torch.uint32)
    with pytest.raises(ValueError, match="shape"):
        validate_packed_checkpoint(bad_shape)

    missing_ds = copy.deepcopy(valid)
    missing_ds["stages"][1][0]["downsample"] = None
    with pytest.raises(ValueError, match="downsample is required"):
        validate_packed_checkpoint(missing_ds)

    bad_mode = copy.deepcopy(valid)
    bad_mode["metadata"]["mode"] = "unknown_mode"
    with pytest.raises(ValueError, match="metadata.mode"):
        validate_packed_checkpoint(bad_mode)

    # Extra keys (such as leaked FP32 shadow weights) must be rejected at every level.
    extra_shadow = copy.deepcopy(valid)
    extra_shadow["stages"][0][0]["conv1"]["shadow_weight"] = torch.zeros(1, dtype=torch.float32)
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_shadow)

    extra_top = copy.deepcopy(valid)
    extra_top["extra_blob"] = torch.zeros(1, dtype=torch.float32)
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_top)

    extra_meta = copy.deepcopy(valid)
    extra_meta["metadata"]["unexpected_meta"] = 123
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_meta)

    extra_stem = copy.deepcopy(valid)
    extra_stem["stem"]["extra"] = torch.zeros(1, dtype=torch.float16)
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_stem)

    extra_block = copy.deepcopy(valid)
    extra_block["stages"][0][0]["extra"] = 1
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_block)

    extra_ds = copy.deepcopy(valid)
    extra_ds["stages"][1][0]["downsample"]["extra"] = torch.zeros(1, dtype=torch.float16)
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_ds)

    extra_head = copy.deepcopy(valid)
    extra_head["head"]["extra"] = torch.zeros(1, dtype=torch.float16)
    with pytest.raises(ValueError, match="unexpected key"):
        validate_packed_checkpoint(extra_head)


def test_triton_resnet_load_state_dict_and_half_preserves_runtime_buffers_cpu() -> None:
    torch.manual_seed(11)
    model_a = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained").eval()
    torch.manual_seed(22)
    model_b = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained").eval()

    tri_a = TritonBinaryResNet18.from_qat_model(model_a, device="cpu")
    tri_b = TritonBinaryResNet18.from_qat_model(model_b, device="cpu")

    # Verify calling .half() keeps derived epilogue buffers strictly float32.
    tri_a.half()
    for block in tri_a.binary_conv_blocks():
        assert block._eff_scale.dtype == torch.float32
        assert block._eff_bias.dtype == torch.float32
        assert block.w_packed.dtype == torch.uint32
        assert block._w_packed_t.dtype == torch.uint32

    # Reload model B's state into model A's instance and check derived runtime buffers update.
    tri_a.load_state_dict(tri_b.state_dict())
    for blk_a, blk_b in zip(tri_a.binary_conv_blocks(), tri_b.binary_conv_blocks(), strict=True):
        assert torch.equal(blk_a.w_packed, blk_b.w_packed)
        assert torch.equal(blk_a._w_packed_t, blk_b._w_packed_t)
        assert blk_a._eff_scale.dtype == torch.float32
        assert blk_a._eff_bias.dtype == torch.float32
        assert torch.equal(blk_a._eff_scale, blk_b._eff_scale)
        assert torch.equal(blk_a._eff_bias, blk_b._eff_bias)


def test_export_binary_cli_path_guards_seed_and_mode_validation(tmp_path: Path) -> None:
    model = BinaryCIFARResNet18(in_channels=3, num_classes=100, mode="trained").eval()
    ckpt_path = tmp_path / "run_x" / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": {"dataset": "cifar100", "mode": "trained", "seed": 777},
        },
        ckpt_path,
    )

    out_dir = tmp_path / "packed"
    summary_path = tmp_path / "summary.json"

    # Refuses writing --results-output over input checkpoint even with --overwrite.
    proc_collision = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(out_dir),
            "--results-output",
            str(ckpt_path),
            "--skip-eval",
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_collision.returncode != 0
    assert "refusing to overwrite input checkpoint" in proc_collision.stderr

    # First run succeeds and inherits seed=777 from checkpoint metadata.
    proc_ok = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(out_dir),
            "--results-output",
            str(summary_path),
            "--skip-eval",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_ok.returncode == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["seed"] == 777
    assert summary["entries"][0]["seed"] == 777
    assert summary["entries"][0]["checkpoint_seed"] == 777
    assert summary["entries"][0]["eval_seed"] == 777

    # Explicit --seed overrides eval_seed while preserving checkpoint_seed from metadata.
    override_summary = tmp_path / "summary_override.json"
    proc_override = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(tmp_path / "packed_override"),
            "--results-output",
            str(override_summary),
            "--seed",
            "123",
            "--skip-eval",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_override.returncode == 0
    override_data = json.loads(override_summary.read_text(encoding="utf-8"))
    assert override_data["entries"][0]["checkpoint_seed"] == 777
    assert override_data["entries"][0]["eval_seed"] == 123

    # Refuses --results-output colliding with planned packed checkpoint even with --overwrite.
    colliding_packed = tmp_path / "packed_collide" / "run_x_packed.pt"
    proc_self_collide = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(colliding_packed.parent),
            "--results-output",
            str(colliding_packed),
            "--skip-eval",
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_self_collide.returncode != 0
    assert "conflicting packed and results output path" in proc_self_collide.stderr

    # Second run without --overwrite refuses overwriting existing summary or packed file.
    proc_exists = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(ckpt_path),
            "--output-dir",
            str(tmp_path / "packed2"),
            "--results-output",
            str(summary_path),
            "--skip-eval",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_exists.returncode != 0
    assert "existing output file" in proc_exists.stderr

    # Unknown mode in checkpoint metadata must be rejected, not silently coerced.
    bad_ckpt = tmp_path / "bad_mode.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": {"dataset": "cifar100", "mode": "bogus_mode"},
        },
        bad_ckpt,
    )
    proc_bad_mode = subprocess.run(
        [
            sys.executable,
            "scripts/export_binary.py",
            "--checkpoint",
            str(bad_ckpt),
            "--output-dir",
            str(tmp_path / "packed_bad"),
            "--results-output",
            str(tmp_path / "summary_bad.json"),
            "--skip-eval",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_mode.returncode != 0
    assert "unknown binary mode" in proc_bad_mode.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
@pytest.mark.parametrize(
    ("shape", "dtype", "use_beta"),
    [
        ((1, 32, 1, 1), torch.float16, True),
        ((1, 32, 1, 1), torch.bfloat16, True),
        ((1, 64, 32, 32), torch.float16, True),
        ((7, 64, 7, 11), torch.float32, True),
        ((4, 96, 5, 9), torch.bfloat16, True),
        ((32, 128, 16, 16), torch.float16, True),
        ((4, 256, 8, 8), torch.float32, False),
        ((8, 512, 4, 4), torch.float16, True),
        ((2, 64, 64, 64), torch.float16, True),
    ],
)
def test_pack_activations_triton_matches_ref_random(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    use_beta: bool,
) -> None:
    torch.manual_seed(300 + shape[1] + shape[2])
    x = torch.randn(shape, device="cuda", dtype=dtype)
    beta = (torch.randn(shape[1], device="cuda", dtype=dtype) * 0.7) if use_beta else None

    packed_triton = pack_activations_triton(x, beta)
    packed_ref = pack_activations_ref(x, beta)

    assert packed_triton.dtype == torch.uint32
    assert packed_triton.is_contiguous()
    assert packed_triton.shape == packed_ref.shape
    assert torch.equal(packed_triton, packed_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_pack_activations_triton_boundaries_bit31_and_noncontiguous(dtype: torch.dtype) -> None:
    n, c, h, w = 2, 64, 3, 5
    beta = torch.linspace(-1.0, 1.0, c, device="cuda", dtype=dtype)
    x = torch.empty((n, c, h, w), device="cuda", dtype=dtype)
    # Default: strictly below beta -> all 0s (0x00000000).
    x.copy_(beta.view(1, c, 1, 1) - 1.0)

    # Pixel (0, 0, 0): exact x == beta -> all 1s (0xFFFFFFFF).
    x[0, :, 0, 0] = beta
    # Pixel (0, 0, 1): strictly above beta -> all 1s (0xFFFFFFFF).
    x[0, :, 0, 1] = beta + 0.5
    # Pixel (0, 0, 2): only bit 31 in each word -> 0x80000000.
    x[0, 31, 0, 2] = beta[31]
    x[0, 63, 0, 2] = beta[63] + 0.25
    # Pixel (0, 0, 3): 0x7FFFFFFF (bits 0..30 set, bit 31 clear).
    x[0, :31, 0, 3] = beta[:31] + 0.25
    x[0, 32:63, 0, 3] = beta[32:63] + 0.25
    # Pixel (0, 0, 4): alternating 0xAAAAAAAA.
    x[0, 1::2, 0, 4] = beta[1::2]
    # Pixel (1, 2, 4): alternating 0x55555555.
    x[1, 0::2, 2, 4] = beta[0::2]

    packed_triton = pack_activations_triton(x, beta)
    packed_ref = pack_activations_ref(x, beta)
    assert torch.equal(packed_triton, packed_ref)

    words = packed_triton.cpu().to(torch.int64)
    assert words[0, 0, 0, 0].item() == 0xFFFFFFFF
    assert words[0, 0, 0, 1].item() == 0xFFFFFFFF
    assert words[0, 0, 1, 0].item() == 0xFFFFFFFF
    assert words[0, 0, 2, 0].item() == 0x80000000
    assert words[0, 0, 2, 1].item() == 0x80000000
    assert words[0, 0, 3, 0].item() == 0x7FFFFFFF
    assert words[0, 0, 3, 1].item() == 0x7FFFFFFF
    assert words[0, 0, 4, 0].item() == 0xAAAAAAAA
    assert words[1, 2, 4, 0].item() == 0x55555555
    assert words[1, 0, 0, 0].item() == 0x00000000

    # Also verify non-contiguous channels-last input stride handling.
    x_nhwc = x.to(memory_format=torch.channels_last)
    assert not x_nhwc.is_contiguous()
    packed_noncontig = pack_activations_triton(x_nhwc, beta)
    assert torch.equal(packed_noncontig, packed_ref)

    # Verify (+inf - +inf -> NaN -> bit 0 / -1) matches RSign(x - beta) on GPU.
    x_inf = torch.zeros(1, 32, 1, 1, device="cuda", dtype=dtype)
    beta_inf = torch.zeros(32, device="cuda", dtype=dtype)
    x_inf[0, 0, 0, 0] = float("inf")
    beta_inf[0] = float("inf")
    x_inf[0, 1, 0, 0] = float("inf")
    beta_inf[1] = 0.0
    assert torch.equal(pack_activations_triton(x_inf, beta_inf), pack_activations_ref(x_inf, beta_inf))
