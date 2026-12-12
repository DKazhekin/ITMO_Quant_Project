"""Tests for W1A1 binary layers, BinaryCIFARResNet18 ablation modes, and 1-bit PTQ."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from itmo_quant.models import (
    BINARY_MODES,
    ApproxSignSTE,
    BinaryCIFARResNet18,
    BinaryConv2d,
    BiRealBasicBlock,
    CIFARResNet18,
    MLPHead,
    RSign,
    approx_sign,
    sign_binary,
)
from itmo_quant.train import (
    PTQBinaryConv2d,
    TrainConfig,
    apply_1bit_ptq,
    calibrate_ptq_thresholds,
    count_parameters,
    evaluate_1bit_ptq,
    set_seed,
    train_model,
)


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _make_loader(
    num_samples: int,
    in_channels: int,
    num_classes: int,
    seed: int,
    size: int = 16,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(num_samples, in_channels, size, size, generator=generator)
    targets = torch.randint(0, num_classes, (num_samples,), generator=generator)
    return DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)


def _run_two_steps(model: BinaryCIFARResNet18, num_classes: int = 8) -> dict[str, torch.Tensor]:
    """Run two AdamW training steps and return parameter gradients from the last step."""
    model.train()
    model.apply_train_mode_constraints()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    generator = torch.Generator().manual_seed(99)
    last_grads: dict[str, torch.Tensor] = {}
    for _ in range(2):
        inputs = torch.randn(4, 3, 16, 16, generator=generator)
        targets = torch.randint(0, num_classes, (4,), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        last_grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        optimizer.step()
    return last_grads


def test_sign_binary_convention() -> None:
    x = torch.tensor([-2.5, -1e-7, -0.0, 0.0, 1e-7, 3.0], dtype=torch.float32)
    y = sign_binary(x)
    expected = torch.tensor([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    assert torch.equal(y, expected)
    assert y.dtype == x.dtype
    assert set(y.tolist()) == {-1.0, 1.0}


def test_approx_sign_ste_forward_and_backward() -> None:
    values = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
    x = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    y = ApproxSignSTE.apply(x)
    expected_fwd = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    assert torch.equal(y, expected_fwd)

    weights = torch.tensor([2.0, 3.0, 1.5, -0.5, 4.0, 5.0, -2.0])
    (y * weights).sum().backward()

    expected_deriv = torch.tensor([0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0])
    assert x.grad is not None
    assert torch.allclose(x.grad, expected_deriv * weights, atol=1e-6)

    # Also verify exact unit-gradient values at the 5 reference points.
    x_ref = torch.tensor([-1.5, -0.5, 0.0, 0.5, 1.5], requires_grad=True)
    approx_sign(x_ref).sum().backward()
    assert x_ref.grad is not None
    assert torch.allclose(x_ref.grad, torch.tensor([0.0, 1.0, 2.0, 1.0, 0.0]), atol=1e-6)


def test_rsign_threshold_and_gradients() -> None:
    rsign = RSign(channels=3)
    with torch.no_grad():
        rsign.beta.copy_(torch.tensor([-0.25, 0.5, 0.0]))

    # Construct x with exact boundary hits (x == beta), strictly below, and strictly above.
    x = torch.tensor(
        [
            [
                [[-0.25, -0.35], [-0.15, -0.25]],
                [[0.5, 0.4], [0.6, 0.49]],
                [[0.0, -0.1], [0.2, 0.0]],
            ]
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    out = rsign(x)
    expected = torch.tensor(
        [
            [
                [[1.0, -1.0], [1.0, 1.0]],
                [[1.0, -1.0], [1.0, -1.0]],
                [[1.0, -1.0], [1.0, 1.0]],
            ]
        ],
        dtype=torch.float32,
    )
    assert torch.equal(out, expected)

    upstream = torch.arange(1, out.numel() + 1, dtype=torch.float32).view_as(out)
    (out * upstream).sum().backward()

    assert x.grad is not None
    assert rsign.beta.grad is not None
    assert torch.all(x.grad.abs() > 0)
    assert torch.all(rsign.beta.grad.abs() > 0)
    # Since input to approx_sign is (x - beta), dL/dbeta == -sum_{N,H,W} dL/dx.
    assert torch.allclose(rsign.beta.grad, -x.grad.sum(dim=(0, 2, 3)), atol=1e-6)


@pytest.mark.parametrize("stride", [1, 2])
def test_binary_conv2d_matches_reference_and_exports_params(stride: int) -> None:
    set_seed(7)
    conv = BinaryConv2d(in_channels=4, out_channels=6, kernel_size=3, stride=stride, padding=1)
    with torch.no_grad():
        conv.rsign.beta.copy_(torch.tensor([-0.3, 0.0, 0.25, 0.6]))
        # Include an exact zero weight to verify the 0 -> +1 bit convention.
        conv.weight[0, 0, 0, 0] = 0.0

    x = torch.randn(2, 4, 8, 8)
    alpha_ref = conv.weight.detach().abs().mean(dim=(1, 2, 3), keepdim=True)
    w_ref = sign_binary(conv.weight.detach()) * alpha_ref
    x_ref = sign_binary(x - conv.rsign.beta.detach().view(1, -1, 1, 1))
    expected = F.conv2d(x_ref, w_ref, bias=None, stride=stride, padding=1)

    conv.train()
    out_train = conv(x)
    assert torch.allclose(out_train, expected, atol=1e-6)

    conv.eval()
    with torch.inference_mode():
        out_eval = conv(x)
    assert torch.allclose(out_eval, expected, atol=1e-6)

    exported = conv.export_binary_params()
    assert set(exported) == {"w_bits", "alpha", "rsign_beta"}
    assert exported["w_bits"].dtype == torch.bool
    assert exported["w_bits"].shape == conv.weight.shape
    assert exported["alpha"].shape == (6,)
    assert exported["rsign_beta"].shape == (4,)
    assert not exported["w_bits"].requires_grad
    assert not exported["alpha"].requires_grad
    assert not exported["rsign_beta"].requires_grad
    assert exported["w_bits"][0, 0, 0, 0].item() is True

    w_from_export = torch.where(exported["w_bits"], 1.0, -1.0) * exported["alpha"].view(-1, 1, 1, 1)
    x_from_export = sign_binary(x - exported["rsign_beta"].view(1, -1, 1, 1))
    out_from_export = F.conv2d(x_from_export, w_from_export, bias=None, stride=stride, padding=1)
    assert torch.allclose(out_from_export, expected, atol=1e-6)

    # Mutating exported buffers must not affect the layer parameters.
    exported["rsign_beta"].fill_(99.0)
    assert not torch.allclose(conv.rsign.beta, exported["rsign_beta"])


@pytest.mark.parametrize(
    ("in_channels", "num_classes", "shape", "expected"),
    [
        (3, 100, (2, 3, 32, 32), (2, 100)),
        (1, 12, (2, 1, 64, 64), (2, 12)),
    ],
)
def test_binary_resnet18_structure_and_shapes(
    in_channels: int,
    num_classes: int,
    shape: tuple[int, ...],
    expected: tuple[int, ...],
) -> None:
    model = BinaryCIFARResNet18(in_channels=in_channels, num_classes=num_classes).eval()
    with torch.inference_mode():
        logits = model(torch.randn(*shape))
    assert logits.shape == expected
    assert torch.isfinite(logits).all()

    bin_convs = [
        module
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4)
        for module in layer.modules()
        if isinstance(module, BinaryConv2d)
    ]
    assert len(bin_convs) == 16
    assert len(model.binary_conv_layers()) == 16
    assert all(conv.kernel_size == 3 for conv in bin_convs)

    # Verify identical MLPHead class and geometry to CIFARResNet18.
    fp_model = CIFARResNet18(in_channels=in_channels, num_classes=num_classes)
    assert type(model.head) is MLPHead
    assert type(model.head) is type(fp_model.head)
    assert model.head.fc1.weight.shape == fp_model.head.fc1.weight.shape
    assert model.head.fc2.weight.shape == fp_model.head.fc2.weight.shape

    # No ReLU inside residual blocks or stem; only final_relu and MLPHead.relu exist.
    for block in model.modules():
        if isinstance(block, BiRealBasicBlock):
            assert not any(isinstance(sub, nn.ReLU) for sub in block.modules())
    assert isinstance(model.final_relu, nn.ReLU)

    with pytest.raises(ValueError, match="unknown binary mode"):
        BinaryCIFARResNet18(mode="invalid_mode")


def test_random_modes_have_identical_initial_weights() -> None:
    set_seed(42)
    frozen_model = BinaryCIFARResNet18(in_channels=3, num_classes=100, mode="random_frozen_all")
    set_seed(42)
    train_bn_model = BinaryCIFARResNet18(in_channels=3, num_classes=100, mode="random_train_bn")

    assert list(frozen_model.state_dict().keys()) == list(train_bn_model.state_dict().keys())
    for key, tensor_a in frozen_model.state_dict().items():
        tensor_b = train_bn_model.state_dict()[key]
        assert torch.equal(tensor_a, tensor_b), f"mismatch on initial tensor {key}"


def test_mode_random_frozen_all_isolation() -> None:
    set_seed(11)
    model = BinaryCIFARResNet18(in_channels=3, num_classes=8, mode="random_frozen_all")

    for name, param in model.named_parameters():
        if name.startswith("head."):
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False, f"expected {name} to be frozen"

    for module in model.modules():
        if isinstance(module, RSign):
            assert torch.equal(module.beta, torch.zeros_like(module.beta))

    before = _snapshot_state(model)
    _run_two_steps(model, num_classes=8)
    after = model.state_dict()

    for name, before_tensor in before.items():
        if name.startswith("head."):
            assert not torch.equal(before_tensor, after[name]), f"expected {name} to update"
        else:
            assert torch.equal(before_tensor, after[name]), f"frozen tensor {name} changed"


def test_mode_random_train_bn_isolation() -> None:
    set_seed(12)
    model = BinaryCIFARResNet18(in_channels=3, num_classes=8, mode="random_train_bn")

    bn_param_names = {
        f"{mod_name}.{param_name}"
        for mod_name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm2d)
        for param_name, _ in mod.named_parameters(recurse=False)
    }
    assert len(bn_param_names) > 0

    for name, param in model.named_parameters():
        if name.startswith("head.") or name in bn_param_names:
            assert param.requires_grad is True, f"expected {name} to be trainable"
        else:
            assert param.requires_grad is False, f"expected {name} to be frozen"

    before = _snapshot_state(model)
    _run_two_steps(model, num_classes=8)
    after = model.state_dict()

    for module in model.modules():
        if isinstance(module, RSign):
            assert torch.equal(module.beta, torch.zeros_like(module.beta))

    bn_buffer_names = {
        f"{mod_name}.{buf_name}"
        for mod_name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm2d)
        for buf_name in ("running_mean", "running_var", "num_batches_tracked")
    }

    for name, before_tensor in before.items():
        if name.startswith("head.") or name in bn_param_names or name in bn_buffer_names:
            assert not torch.equal(before_tensor, after[name]), f"expected {name} to update"
        else:
            assert torch.equal(before_tensor, after[name]), f"frozen tensor {name} changed"


def test_mode_trained_updates_all_parameter_groups() -> None:
    set_seed(13)
    model = BinaryCIFARResNet18(in_channels=3, num_classes=8, mode="trained")
    assert all(param.requires_grad for param in model.parameters())

    before = _snapshot_state(model)
    last_grads = _run_two_steps(model, num_classes=8)
    after = model.state_dict()

    bin_weight_names = [
        f"{name}.weight"
        for name, mod in model.named_modules()
        if isinstance(mod, BinaryConv2d)
    ]
    rsign_beta_names = [
        f"{name}.beta" for name, mod in model.named_modules() if isinstance(mod, RSign)
    ]
    bn_weight_names = [
        f"{name}.weight" for name, mod in model.named_modules() if isinstance(mod, nn.BatchNorm2d)
    ]
    head_param_names = [f"head.{name}" for name, _ in model.head.named_parameters()]

    for group_name, names in (
        ("binary conv weights", bin_weight_names),
        ("RSign beta", rsign_beta_names),
        ("BatchNorm affine", bn_weight_names),
        ("MLP head", head_param_names),
    ):
        assert len(names) > 0
        for param_name in names:
            assert param_name in last_grads, f"missing gradient for {group_name} ({param_name})"
            assert last_grads[param_name].abs().sum().item() > 0.0, (
                f"zero gradient for {group_name} ({param_name})"
            )
            assert not torch.equal(before[param_name], after[param_name]), (
                f"{group_name} ({param_name}) did not update"
            )


def test_random_frozen_all_with_train_model_callback(tmp_path: Path) -> None:
    num_classes = 4
    train_loader = _make_loader(8, 3, num_classes, seed=20)
    val_loader = _make_loader(4, 3, num_classes, seed=21)
    test_loader = _make_loader(4, 3, num_classes, seed=22)

    set_seed(20)
    model = BinaryCIFARResNet18(in_channels=3, num_classes=num_classes, mode="random_frozen_all")
    before = _snapshot_state(model)

    config = TrainConfig(
        epochs=2,
        lr=1e-2,
        weight_decay=1e-4,
        optimizer="adamw",
        warmup_epochs=1,
        use_amp=False,
        seed=20,
        eval_fp16=False,
        checkpoint_dir=tmp_path / "ckpt",
        run_dir=tmp_path / "runs",
        run_name="bin_frozen",
    )
    metrics = train_model(
        model,
        train_loader,
        val_loader,
        test_loader,
        config,
        torch.device("cpu"),
        on_epoch_train_start=lambda m: m.apply_train_mode_constraints(),
    )
    assert 0.0 <= metrics["test_fp32"]["top1"] <= 100.0

    after = model.state_dict()
    for name, before_tensor in before.items():
        if not name.startswith("head."):
            assert torch.equal(before_tensor, after[name]), f"frozen tensor {name} changed"


def test_apply_1bit_ptq_and_evaluate(tmp_path: Path) -> None:
    set_seed(30)
    fp_model = CIFARResNet18(in_channels=3, num_classes=12).eval()
    fp_before = _snapshot_state(fp_model)

    ptq_model = apply_1bit_ptq(fp_model).eval()

    # Original FP model must remain unmodified.
    for key, tensor in fp_before.items():
        assert torch.equal(tensor, fp_model.state_dict()[key])
    assert not any(isinstance(mod, PTQBinaryConv2d) for mod in fp_model.modules())

    # Exactly 16 hidden 3x3 convs replaced; stem, downsample 1x1, BN, ReLU, head intact.
    ptq_convs = [mod for mod in ptq_model.modules() if isinstance(mod, PTQBinaryConv2d)]
    assert len(ptq_convs) == 16
    assert isinstance(ptq_model.conv1, nn.Conv2d)
    assert torch.equal(ptq_model.conv1.weight, fp_model.conv1.weight)

    remaining_hidden_3x3 = [
        mod
        for layer in (ptq_model.layer1, ptq_model.layer2, ptq_model.layer3, ptq_model.layer4)
        for mod in layer.modules()
        if isinstance(mod, nn.Conv2d) and mod.kernel_size == (3, 3)
    ]
    assert len(remaining_hidden_3x3) == 0

    for stage_name in ("layer2", "layer3", "layer4"):
        fp_ds = getattr(fp_model, stage_name)[0].downsample
        ptq_ds = getattr(ptq_model, stage_name)[0].downsample
        assert isinstance(ptq_ds[0], nn.Conv2d)
        assert ptq_ds[0].kernel_size == (1, 1)
        assert torch.equal(ptq_ds[0].weight, fp_ds[0].weight)
        assert torch.equal(ptq_ds[1].weight, fp_ds[1].weight)

    assert torch.equal(ptq_model.head.fc1.weight, fp_model.head.fc1.weight)
    assert torch.equal(ptq_model.head.fc2.weight, fp_model.head.fc2.weight)

    with torch.inference_mode():
        logits = ptq_model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 12)
    assert torch.isfinite(logits).all()

    # End-to-end checkpoint load + calibrated PTQ evaluation + metrics.json write.
    ckpt_path = tmp_path / "fp_best.pt"
    torch.save({"model_state_dict": fp_model.state_dict()}, ckpt_path)
    out_dir = tmp_path / "ptq_run"
    calib_loader = _make_loader(8, 3, 12, seed=32, size=32)
    test_loader = _make_loader(8, 3, 12, seed=31, size=32)

    assert count_parameters(ptq_model)["trainable"] == 0

    thresholds = calibrate_ptq_thresholds(fp_model, calib_loader, device="cpu", max_batches=2)
    assert len(thresholds) == 16
    calibrated_ptq = apply_1bit_ptq(fp_model, channel_thresholds=thresholds).eval()

    # Calibrated PTQ must realize both -1 and +1 on post-ReLU inputs and vary across inputs.
    observed_signs: list[tuple[bool, bool]] = []

    def _check_sign_hook(module: PTQBinaryConv2d, inputs: tuple[torch.Tensor, ...]) -> None:
        x = inputs[0]
        threshold = module.beta.to(dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
        x_bin = sign_binary(x - threshold)
        observed_signs.append((bool((x_bin > 0).any()), bool((x_bin < 0).any())))

    hooks = [
        mod.register_forward_pre_hook(_check_sign_hook)
        for mod in calibrated_ptq.modules()
        if isinstance(mod, PTQBinaryConv2d)
    ]
    try:
        with torch.inference_mode():
            out_a = calibrated_ptq(torch.randn(2, 3, 32, 32))
            out_b = calibrated_ptq(torch.randn(2, 3, 32, 32) + 2.0)
    finally:
        for h in hooks:
            h.remove()

    assert len(observed_signs) == 32
    assert all(has_pos and has_neg for has_pos, has_neg in observed_signs)
    assert not torch.allclose(out_a, out_b)

    metrics = evaluate_1bit_ptq(
        fp_checkpoint_path=ckpt_path,
        in_channels=3,
        num_classes=12,
        test_loader=test_loader,
        device="cpu",
        calib_loader=calib_loader,
        output_dir=out_dir,
    )
    assert metrics["mode"] == "ptq"
    assert metrics["calibrated_thresholds"] is True
    assert metrics["params"]["trainable"] == 0
    assert "source_fp32" in metrics
    assert "source_checkpoint_sha256" in metrics
    assert 0.0 <= metrics["test_fp32"]["top1"] <= 100.0
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["test_fp32"] == metrics["test_fp32"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
def test_mode_trained_amp_updates_all_binary_layers_on_cuda() -> None:
    set_seed(77)
    device = torch.device("cuda")
    model = BinaryCIFARResNet18(in_channels=3, num_classes=12, mode="trained").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    inputs = torch.randn(16, 3, 32, 32, device=device)
    targets = torch.randint(0, 12, (16,), device=device)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(inputs)
        loss = criterion(logits, targets)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    for name, mod in model.named_modules():
        if isinstance(mod, BinaryConv2d):
            assert mod.weight.grad is not None
            assert torch.isfinite(mod.weight.grad).all()
            assert mod.weight.grad.abs().sum().item() > 0.0
            assert mod.rsign.beta.grad is not None
            assert torch.isfinite(mod.rsign.beta.grad).all()
            assert mod.rsign.beta.grad.abs().sum().item() > 0.0

    scaler.step(optimizer)
    scaler.update()

    after = model.state_dict()
    for name, mod in model.named_modules():
        if isinstance(mod, BinaryConv2d):
            assert not torch.equal(before[f"{name}.weight"], after[f"{name}.weight"])
            assert not torch.equal(before[f"{name}.rsign.beta"], after[f"{name}.rsign.beta"])


def test_binary_modes_constant() -> None:
    assert BINARY_MODES == ("trained", "random_frozen_all", "random_train_bn")
