"""End-to-end GPU tests for packed checkpoint export and TritonBinaryResNet18."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from itmo_quant.models import BINARY_MODES, BinaryCIFARResNet18, RSign
from itmo_quant.triton_kernels import (
    TritonBinaryConvBNBlock,
    TritonBinaryResNet18,
    evaluate_triton_vs_qat,
    export_binary_checkpoint,
    unpack_binary_weights,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")


def _populate_realistic_state(
    model: BinaryCIFARResNet18,
    mode: str,
    seed: int,
    *,
    class_margin: float = 0.0,
) -> None:
    """Populate realistic BN stats and RSign thresholds matching the ablation mode."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if mode in ("trained", "random_train_bn"):
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    c = module.num_features
                    module.weight.copy_(torch.empty(c).uniform_(0.7, 1.3, generator=gen))
                    module.bias.copy_(torch.empty(c).uniform_(-0.2, 0.2, generator=gen))
                    module.running_mean.copy_(torch.empty(c).uniform_(-0.3, 0.3, generator=gen))
                    module.running_var.copy_(torch.empty(c).uniform_(0.5, 1.8, generator=gen))
        if mode == "trained":
            for module in model.modules():
                if isinstance(module, RSign):
                    c = module.channels
                    module.beta.copy_(torch.empty(c).uniform_(-0.35, 0.35, generator=gen))
        if class_margin > 0.0:
            num_classes = model.head.fc2.out_features
            model.head.fc2.bias.zero_()
            model.head.fc2.bias[seed % num_classes] = class_margin


def _reference_conv_bn_block_fp16(
    block: TritonBinaryConvBNBlock,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact float64-dot + float32-epilogue -> float16 reference for one TritonBinaryConvBNBlock."""
    x_bin = torch.where(
        (x.float() - block.rsign_beta.float().view(1, -1, 1, 1)) >= 0.0,
        1.0,
        -1.0,
    )
    w_bin = unpack_binary_weights(block.w_packed, c_in=block.in_channels, kernel_size=3)
    dot_f64 = F.conv2d(
        x_bin.double(),
        w_bin.double(),
        bias=None,
        stride=block.stride,
        padding=block.padding,
    )
    eff_scale = block.alpha.float() * block.bn_scale.float()
    out_f32 = dot_f64.float() * eff_scale.view(1, -1, 1, 1) + block.bn_bias.float().view(
        1, -1, 1, 1
    )
    if residual is not None:
        out_f32 = out_f32 + residual.float()
    return out_f32.to(dtype=torch.float16)


def _reference_packed_resnet_fp16(
    triton_model: TritonBinaryResNet18,
    x_fp16: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run an exact PyTorch reference matching TritonBinaryResNet18's float16 rounding points."""
    x = triton_model.stem(x_fp16)
    block_outputs: list[torch.Tensor] = []
    for stage in (
        triton_model.layer1,
        triton_model.layer2,
        triton_model.layer3,
        triton_model.layer4,
    ):
        for block in stage:
            if block.downsample_conv is not None:
                shortcut = block.downsample_pool(x) if block.downsample_pool is not None else x
                shortcut = block.downsample_conv(shortcut)
            else:
                shortcut = x
            x = _reference_conv_bn_block_fp16(block.conv1, x, residual=shortcut)
            x = _reference_conv_bn_block_fp16(block.conv2, x, residual=x)
            block_outputs.append(x)
    x = F.relu(x)
    x = triton_model.avgpool(x)
    x = torch.flatten(x, 1)
    logits = triton_model.head(x)
    return logits, block_outputs


def _assert_no_fp32_tensors(obj: object, prefix: str = "") -> None:
    if isinstance(obj, torch.Tensor):
        assert obj.dtype in (torch.uint32, torch.float16), (
            f"unexpected dtype {obj.dtype} at {prefix}; packed checkpoints must use only "
            "uint32 and float16"
        )
    elif isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _assert_no_fp32_tensors(value, next_prefix)
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            _assert_no_fp32_tensors(value, f"{prefix}[{idx}]")


@pytest.mark.parametrize("mode", BINARY_MODES)
@pytest.mark.parametrize(
    ("in_channels", "num_classes", "spatial"),
    [
        (3, 100, (32, 32)),
        (1, 12, (64, 64)),
    ],
)
def test_triton_resnet18_matches_exact_fp16_step_reference_and_qat(
    tmp_path: Path,
    mode: str,
    in_channels: int,
    num_classes: int,
    spatial: tuple[int, int],
) -> None:
    seed = 500 + BINARY_MODES.index(mode) * 17 + num_classes
    torch.manual_seed(seed)
    qat_model = BinaryCIFARResNet18(
        in_channels=in_channels,
        num_classes=num_classes,
        mode=mode,
    )
    # Controlled class margin ensures deterministic argmax comparison against QAT FP32.
    _populate_realistic_state(qat_model, mode=mode, seed=seed + 1, class_margin=2.5)
    qat_model.eval()

    qat_path = tmp_path / f"qat_{mode}_{in_channels}.pt"
    packed_path = tmp_path / f"packed_{mode}_{in_channels}.pt"
    torch.save(
        {
            "model_state_dict": qat_model.state_dict(),
            "metadata": {"mode": mode},
        },
        qat_path,
    )

    export_info = export_binary_checkpoint(qat_path, packed_path)
    stats = export_info["size_stats"]
    assert stats["num_binary_layers"] == 16
    assert stats["binary_conv_compression_ratio"] == pytest.approx(32.0)
    assert stats["file_compression_ratio"] > 15.0

    raw_packed = torch.load(packed_path, map_location="cpu", weights_only=True)
    _assert_no_fp32_tensors(raw_packed)

    device = torch.device("cuda")
    qat_model = qat_model.to(device).eval()
    triton_model = TritonBinaryResNet18.from_packed_checkpoint(packed_path, device=device)
    assert len(triton_model.binary_conv_blocks()) == 16

    h, w = spatial
    x = torch.randn(4, in_channels, h, w, device=device, dtype=torch.float32)
    x_fp16 = x.half()

    # 1) Implementation exactness: isolated per-block check AND end-to-end vs FP16-step reference.
    with torch.inference_mode():
        ref_logits_fp16, _ = _reference_packed_resnet_fp16(triton_model, x_fp16)

        cur = triton_model.stem(x_fp16)
        block_idx = 0
        for stage in (
            triton_model.layer1,
            triton_model.layer2,
            triton_model.layer3,
            triton_model.layer4,
        ):
            for block in stage:
                tri_out = block(cur)
                if block.downsample_conv is not None:
                    sc = block.downsample_pool(cur) if block.downsample_pool is not None else cur
                    sc = block.downsample_conv(sc)
                else:
                    sc = cur
                ref_mid = _reference_conv_bn_block_fp16(block.conv1, cur, residual=sc)
                ref_out = _reference_conv_bn_block_fp16(block.conv2, ref_mid, residual=ref_mid)
                torch.testing.assert_close(
                    tri_out.float(),
                    ref_out.float(),
                    rtol=2e-3,
                    atol=4e-3,
                    msg=f"block {block_idx} mismatch vs exact FP16-step reference",
                )
                cur = tri_out
                block_idx += 1

        logits_tri = triton_model(x_fp16)
        logits_tri_from_f32 = triton_model(x)

    assert logits_tri.shape == (4, num_classes)
    assert logits_tri.dtype == torch.float16
    assert torch.isfinite(logits_tri).all()
    assert torch.equal(logits_tri, logits_tri_from_f32)

    torch.testing.assert_close(
        logits_tri.float(),
        ref_logits_fp16.float(),
        rtol=2e-3,
        atol=1e-2,
        msg="end-to-end mismatch vs exact FP16-step reference",
    )

    # 2) FP16/W1A1 deployment vs QAT FP32 reference (with controlled class margin).
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode():
            logits_qat = qat_model(x)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    cos_sim = F.cosine_similarity(logits_tri.float(), logits_qat.float(), dim=1)
    assert float(cos_sim.min().item()) > 0.95, f"low cosine similarity: {cos_sim.tolist()}"
    assert torch.equal(logits_tri.argmax(dim=1), logits_qat.argmax(dim=1))


def test_triton_resnet18_reload_state_dict_and_half_on_cuda() -> None:
    """Loading a second model's state_dict and calling .half() must refresh runtime buffers."""
    device = torch.device("cuda")
    torch.manual_seed(111)
    qat_a = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained")
    _populate_realistic_state(qat_a, mode="trained", seed=112)
    qat_a.eval()

    torch.manual_seed(222)
    qat_b = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained")
    _populate_realistic_state(qat_b, mode="trained", seed=223)
    qat_b.eval()

    tri = TritonBinaryResNet18.from_qat_model(qat_a, device=device)
    tri_b_fresh = TritonBinaryResNet18.from_qat_model(qat_b, device=device)

    x = torch.randn(4, 3, 32, 32, device=device, dtype=torch.float16)
    with torch.inference_mode():
        out_a = tri(x)
        out_b_fresh = tri_b_fresh(x)
    assert not torch.equal(out_a, out_b_fresh)

    # Load model B's state into the existing instance and verify bit-exact agreement.
    tri.load_state_dict(tri_b_fresh.state_dict())
    with torch.inference_mode():
        out_b_reloaded = tri(x)
    assert torch.equal(out_b_reloaded, out_b_fresh)

    # Calling .half() must keep derived epilogue factors in float32 and preserve exact outputs.
    tri.half()
    for block in tri.binary_conv_blocks():
        assert block._eff_scale.dtype == torch.float32
        assert block._eff_bias.dtype == torch.float32
    with torch.inference_mode():
        out_b_after_half = tri(x)
    assert torch.equal(out_b_after_half, out_b_fresh)


def test_evaluate_triton_vs_qat_helper_preserves_modes_and_tf32() -> None:
    torch.manual_seed(909)
    device = torch.device("cuda")
    qat_model = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="random_frozen_all")
    _populate_realistic_state(qat_model, mode="random_frozen_all", seed=910, class_margin=2.5)
    # Put QAT model in train() so head is train=True while frozen backbone BNs remain eval.
    qat_model.train()
    before_modes = {name: mod.training for name, mod in qat_model.named_modules()}
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_matmul = torch.backends.cuda.matmul.allow_tf32

    triton_model = TritonBinaryResNet18.from_qat_model(qat_model, device=device)

    inputs = torch.randn(16, 3, 32, 32)
    targets = torch.randint(0, 12, (16,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=False)

    metrics = evaluate_triton_vs_qat(qat_model, triton_model, loader, device=device)
    assert metrics["qat_fp32"]["num_samples"] == 16
    assert metrics["triton_w1a1"]["num_samples"] == 16
    assert metrics["mean_logit_cosine_sim"] > 0.99
    assert metrics["prediction_agreement_pct"] == 100.0

    after_modes = {name: mod.training for name, mod in qat_model.named_modules()}
    assert after_modes == before_modes
    assert torch.backends.cudnn.allow_tf32 == prev_cudnn
    assert torch.backends.cuda.matmul.allow_tf32 == prev_matmul

    # Verify QAT model remains trainable (no inference tensors) with a real train + backward step.
    qat_trainable = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained")
    _populate_realistic_state(qat_trainable, mode="trained", seed=911, class_margin=2.5)
    qat_trainable.train()
    tri_trainable = TritonBinaryResNet18.from_qat_model(qat_trainable, device=device)

    # Evaluate starting from CPU qat_trainable inside an outer inference_mode() so .to(dev)
    # must explicitly exit inference_mode() to keep BatchNorm buffers trainable afterward.
    with torch.inference_mode():
        evaluate_triton_vs_qat(qat_trainable, tri_trainable, loader, device=device)
    assert qat_trainable.bn1.training is True

    bn_mean_before = qat_trainable.bn1.running_mean.detach().clone()
    optimizer = torch.optim.SGD(qat_trainable.parameters(), lr=1e-2)
    optimizer.zero_grad(set_to_none=True)
    x_step = torch.randn(4, 3, 32, 32, device=device)
    y_step = torch.randint(0, 12, (4,), device=device)
    loss = F.cross_entropy(qat_trainable(x_step), y_step)
    loss.backward()
    optimizer.step()
    assert not torch.equal(qat_trainable.bn1.running_mean, bn_mean_before)
