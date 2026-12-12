"""Tests for the full-precision ResNet-18 and the training utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from itmo_quant.models import BasicBlockFP, CIFARResNet18, MLPHead
from itmo_quant.train import (
    TrainConfig,
    count_parameters,
    evaluate_model,
    set_seed,
    train_model,
)


def _make_loader(
    num_samples: int,
    in_channels: int,
    num_classes: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(num_samples, in_channels, 32, 32, generator=generator)
    targets = torch.randint(0, num_classes, (num_samples,), generator=generator)
    return DataLoader(TensorDataset(inputs, targets), batch_size=4, shuffle=False)


@pytest.mark.parametrize(
    ("in_channels", "num_classes", "shape", "expected"),
    [
        (3, 100, (2, 3, 32, 32), (2, 100)),
        (1, 12, (2, 1, 64, 64), (2, 12)),
    ],
)
def test_cifar_resnet18_output_shape(
    in_channels: int,
    num_classes: int,
    shape: tuple[int, ...],
    expected: tuple[int, ...],
) -> None:
    model = CIFARResNet18(in_channels=in_channels, num_classes=num_classes).eval()
    with torch.inference_mode():
        logits = model(torch.randn(*shape))
    assert logits.shape == expected


def test_cifar_resnet18_has_sixteen_hidden_3x3_convolutions() -> None:
    model = CIFARResNet18()
    hidden_convs = [
        module
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4)
        for module in layer.modules()
        if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3)
    ]
    assert len(hidden_convs) == 16
    assert all(module.bias is None for module in hidden_convs)

    # The stem is a single stride-1 3x3 convolution without pooling.
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert not any(isinstance(module, nn.MaxPool2d) for module in model.modules())


def test_mlp_head_structure() -> None:
    head = MLPHead(in_features=512, hidden_dim=256, num_classes=100)
    assert isinstance(head.fc1, nn.Linear)
    assert head.fc1.in_features == 512
    assert head.fc1.out_features == 256
    assert isinstance(head.relu, nn.ReLU)
    assert isinstance(head.fc2, nn.Linear)
    assert head.fc2.in_features == 256
    assert head.fc2.out_features == 100

    with torch.inference_mode():
        assert head(torch.randn(2, 512)).shape == (2, 100)


def test_basic_block_projection_shortcut() -> None:
    block = BasicBlockFP(64, 128, stride=2)
    assert block.downsample is not None
    with torch.inference_mode():
        assert block(torch.randn(2, 64, 8, 8)).shape == (2, 128, 4, 4)

    identity_block = BasicBlockFP(64, 64, stride=1)
    assert identity_block.downsample is None


def test_set_seed_and_count_parameters() -> None:
    set_seed(123)
    first = torch.randn(4)
    set_seed(123)
    second = torch.randn(4)
    assert torch.equal(first, second)

    model = CIFARResNet18(in_channels=1, num_classes=12)
    counts = count_parameters(model)
    assert counts["total"] == counts["trainable"] > 0

    model.head.fc2.weight.requires_grad_(False)
    frozen_counts = count_parameters(model)
    assert frozen_counts["trainable"] == counts["trainable"] - model.head.fc2.weight.numel()


def _train_tiny_model(tmp_path: Path) -> tuple[dict, list[torch.nn.Module]]:
    num_classes = 4
    train_loader = _make_loader(8, 3, num_classes, seed=0)
    val_loader = _make_loader(4, 3, num_classes, seed=1)
    test_loader = _make_loader(4, 3, num_classes, seed=2)

    config = TrainConfig(
        epochs=2,
        lr=0.01,
        weight_decay=1e-4,
        optimizer="sgd",
        momentum=0.9,
        warmup_epochs=1,
        label_smoothing=0.0,
        use_amp=False,
        seed=0,
        eval_fp16=False,
        checkpoint_dir=tmp_path / "checkpoints",
        run_dir=tmp_path / "runs",
        run_name="tiny",
    )
    model = CIFARResNet18(in_channels=3, num_classes=num_classes)
    callback_calls: list[torch.nn.Module] = []

    def on_epoch_train_start(module: nn.Module) -> None:
        assert module.training
        callback_calls.append(module)

    metrics = train_model(
        model,
        train_loader,
        val_loader,
        test_loader,
        config,
        torch.device("cpu"),
        extra_metadata={"tag": "tiny"},
        on_epoch_train_start=on_epoch_train_start,
    )
    return metrics, callback_calls


def test_train_model_end_to_end(tmp_path: Path) -> None:
    metrics, callback_calls = _train_tiny_model(tmp_path)

    checkpoint_path = tmp_path / "checkpoints" / "best.pt"
    history_path = tmp_path / "runs" / "tiny" / "history.csv"
    metrics_path = tmp_path / "runs" / "tiny" / "metrics.json"
    assert checkpoint_path.is_file()
    assert history_path.is_file()
    assert metrics_path.is_file()
    assert len(callback_calls) == 2

    with history_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert [int(row["epoch"]) for row in rows] == [1, 2]
    assert all(0.0 <= float(row["train_top1"]) <= 100.0 for row in rows)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "config", "epoch", "val_top1", "metadata"):
        assert key in checkpoint
    assert checkpoint["metadata"] == {"tag": "tiny"}
    assert 1 <= checkpoint["epoch"] <= 2

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key in (
        "total_train_time_sec",
        "params",
        "best_epoch",
        "best_val_top1",
        "test_fp32",
        "test_fp16",
        "checkpoint_path",
        "checkpoint_size_bytes",
    ):
        assert key in saved_metrics

    assert saved_metrics["params"]["total"] > 0
    assert saved_metrics["checkpoint_size_bytes"] == checkpoint_path.stat().st_size
    assert saved_metrics["test_fp16"] is None
    assert metrics["best_val_top1"] == saved_metrics["best_val_top1"]
    assert 0.0 <= metrics["test_fp32"]["top1"] <= 100.0
    assert metrics["test_fp32"]["num_samples"] == 4


def test_evaluate_model_returns_percentages() -> None:
    num_classes = 4
    loader = _make_loader(4, 3, num_classes, seed=3)
    model = CIFARResNet18(in_channels=3, num_classes=num_classes).eval()

    result = evaluate_model(model, loader, torch.device("cpu"), fp16=False)

    assert set(result) == {"loss", "top1", "top5", "num_samples"}
    assert result["num_samples"] == 4
    assert result["loss"] >= 0.0
    assert 0.0 <= result["top1"] <= 100.0
    assert 0.0 <= result["top5"] <= 100.0
    assert model.training is False


def test_evaluate_model_preserves_per_module_training_state() -> None:
    num_classes = 4
    loader = _make_loader(4, 3, num_classes, seed=4)
    model = CIFARResNet18(in_channels=3, num_classes=num_classes).train()
    model.bn1.eval()

    evaluate_model(model, loader, torch.device("cpu"), fp16=False)

    assert model.training is True
    assert model.bn1.training is False
    assert model.head.training is True


def test_train_model_rejects_existing_artifacts_without_overwrite(tmp_path: Path) -> None:
    _train_tiny_model(tmp_path)
    with pytest.raises(FileExistsError):
        _train_tiny_model(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
def test_train_model_and_fp16_eval_on_cuda(tmp_path: Path) -> None:
    num_classes = 4
    train_loader = _make_loader(8, 3, num_classes, seed=10)
    val_loader = _make_loader(4, 3, num_classes, seed=11)
    test_loader = _make_loader(4, 3, num_classes, seed=12)

    config = TrainConfig(
        epochs=1,
        lr=0.01,
        weight_decay=1e-4,
        optimizer="sgd",
        warmup_epochs=1,
        use_amp=True,
        seed=7,
        eval_fp16=True,
        checkpoint_dir=tmp_path / "ckpt_cuda",
        run_dir=tmp_path / "runs_cuda",
        run_name="tiny_cuda",
    )
    set_seed(7)
    model = CIFARResNet18(in_channels=3, num_classes=num_classes)
    metrics = train_model(model, train_loader, val_loader, test_loader, config, "cuda")
    assert metrics["test_fp16"] is not None
    assert 0.0 <= metrics["test_fp16"]["top1"] <= 100.0
