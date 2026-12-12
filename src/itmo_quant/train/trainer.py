"""Training and evaluation utilities shared by the full-precision and binary models.

The trainer supports mixed-precision training on CUDA, a linear warmup followed
by cosine learning-rate decay, best-checkpoint tracking, and evaluation in both
float32 and true float16 inference modes.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

__all__ = [
    "TrainConfig",
    "count_parameters",
    "evaluate_model",
    "set_seed",
    "train_model",
]

HISTORY_FIELDS = (
    "epoch",
    "lr",
    "train_loss",
    "train_top1",
    "val_loss",
    "val_top1",
    "epoch_time_sec",
)


@dataclass
class TrainConfig:
    """Hyperparameters and output locations for a training run."""

    epochs: int
    lr: float
    weight_decay: float
    optimizer: str = "sgd"
    momentum: float = 0.9
    warmup_epochs: int = 5
    label_smoothing: float = 0.0
    use_amp: bool = True
    grad_clip_norm: float | None = None
    seed: int = 42
    eval_fp16: bool = False
    overwrite: bool = False
    checkpoint_dir: str | Path = "checkpoints"
    run_dir: str | Path = "runs"
    run_name: str = "run"


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy, and PyTorch random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters of a model."""
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    fp16: bool = False,
) -> dict[str, float]:
    """Evaluate a model and return the mean loss, Top-1, and Top-5 accuracy.

    With ``fp16=True`` the model is deep-copied, cast to half precision, and run
    without autocast, which exercises the same arithmetic as a real float16
    deployment.  The logits are then checked for non-finite values and cast back
    to float32 for the loss and accuracy computation.

    Accuracies are reported in percent.
    """
    device = torch.device(device)
    if fp16 and device.type != "cuda":
        raise RuntimeError("float16 evaluation requires a CUDA device")

    if fp16:
        eval_model = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()
        input_dtype = torch.float16
        previous_modes: dict[nn.Module, bool] = {}
    else:
        eval_model = model
        previous_modes = {module: module.training for module in model.modules()}
        eval_model.eval()
        input_dtype = torch.float32

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    top1_correct = 0
    topk_correct = 0
    num_samples = 0

    try:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            for inputs, targets in loader:
                inputs = inputs.to(device=device, dtype=input_dtype, non_blocking=True)
                targets = targets.to(device=device, dtype=torch.long, non_blocking=True)
                logits = eval_model(inputs)
                if fp16 and logits.dtype != torch.float16:
                    raise RuntimeError(
                        f"expected float16 logits in fp16 evaluation, got {logits.dtype}"
                    )
                if not torch.isfinite(logits).all():
                    mode_label = "float16" if fp16 else "float32"
                    raise RuntimeError(f"{mode_label} inference produced non-finite logits")

                k = min(5, logits.shape[1])
                predictions = logits.topk(k, dim=1).indices
                matches = predictions.eq(targets.unsqueeze(1))
                loss = criterion(logits.float(), targets)

                batch_size = targets.shape[0]
                total_loss += loss.item() * batch_size
                top1_correct += int(matches[:, 0].sum().item())
                topk_correct += int(matches[:, :k].sum().item())
                num_samples += batch_size
    finally:
        if not fp16:
            for module, was_training in previous_modes.items():
                module.train(was_training)

    if num_samples == 0:
        raise ValueError("evaluation loader produced no samples")

    return {
        "loss": total_loss / num_samples,
        "top1": 100.0 * top1_correct / num_samples,
        "top5": 100.0 * topk_correct / num_samples,
        "num_samples": num_samples,
    }


def _config_to_dict(config: TrainConfig) -> dict[str, Any]:
    """Convert a config to a JSON-friendly dictionary."""
    raw = asdict(config)
    return {key: str(value) if isinstance(value, Path) else value for key, value in raw.items()}


def _build_optimizer(parameters: list[nn.Parameter], config: TrainConfig) -> torch.optim.Optimizer:
    name = config.optimizer.lower()
    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"unknown optimizer: {config.optimizer!r}")


def _lr_factor(epoch: int, warmup_epochs: int, total_epochs: int) -> float:
    """Linear warmup followed by cosine decay, expressed as a multiplier."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    decay_epochs = max(1, total_epochs - warmup_epochs)
    progress = min(max((epoch - warmup_epochs) / decay_epochs, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    config: TrainConfig,
    scaler: torch.amp.GradScaler | None,
    on_epoch_train_start: Callable[[nn.Module], None] | None,
) -> tuple[float, float, int]:
    model.train()
    if on_epoch_train_start is not None:
        on_epoch_train_start(model)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_loss = 0.0
    correct = 0
    num_samples = 0
    optimizer_steps = 0

    for inputs, targets in loader:
        inputs = inputs.to(device=device, non_blocking=True)
        targets = targets.to(device=device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            if config.grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                optimizer_steps += 1
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            if config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip_norm)
            optimizer.step()
            optimizer_steps += 1

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        correct += int(logits.detach().argmax(dim=1).eq(targets).sum().item())
        num_samples += batch_size

    if num_samples == 0:
        raise ValueError("training loader produced no samples")
    return total_loss / num_samples, 100.0 * correct / num_samples, optimizer_steps


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: TrainConfig,
    device: torch.device | str,
    extra_metadata: dict | None = None,
    on_epoch_train_start: Callable[[nn.Module], None] | None = None,
) -> dict:
    """Train a model, keep the best checkpoint, and report test metrics.

    Only parameters with ``requires_grad`` are optimized.  ``on_epoch_train_start``
    is called right after ``model.train()`` at the beginning of every epoch, which
    lets callers restore frozen batch-normalization layers to evaluation mode.
    """
    if config.epochs < 1:
        raise ValueError("config.epochs must be at least 1")

    set_seed(config.seed)
    device = torch.device(device)
    model = model.to(device)
    checkpoint_dir = Path(config.checkpoint_dir)
    run_path = Path(config.run_dir) / config.run_name
    best_checkpoint_path = checkpoint_dir / "best.pt"
    metrics_path = run_path / "metrics.json"
    if not config.overwrite and (best_checkpoint_path.exists() or metrics_path.exists()):
        raise FileExistsError(
            f"output artifacts already exist for run '{config.run_name}' "
            f"({best_checkpoint_path} or {metrics_path}); set overwrite=True to replace them"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_path.mkdir(parents=True, exist_ok=True)

    metadata = dict(extra_metadata or {})
    config_dict = _config_to_dict(config)
    params = count_parameters(model)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("model has no trainable parameters")

    optimizer = _build_optimizer(trainable, config)
    warmup_epochs = min(config.warmup_epochs, config.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: _lr_factor(epoch, warmup_epochs, config.epochs),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    use_amp = config.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history: list[dict[str, float | int]] = []
    best_val_top1 = float("-inf")
    best_epoch = 0
    train_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_top1, optimizer_steps = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            config,
            scaler,
            on_epoch_train_start,
        )
        val_metrics = evaluate_model(model, val_loader, device, fp16=False)
        epoch_time = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "train_top1": train_top1,
                "val_loss": val_metrics["loss"],
                "val_top1": val_metrics["top1"],
                "epoch_time_sec": epoch_time,
            }
        )

        if val_metrics["top1"] > best_val_top1:
            best_val_top1 = val_metrics["top1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config_dict,
                    "epoch": epoch,
                    "val_top1": val_metrics["top1"],
                    "metadata": metadata,
                },
                best_checkpoint_path,
            )

        if optimizer_steps > 0:
            scheduler.step()
        print(
            f"epoch {epoch:>3}/{config.epochs}  lr {lr:.6f}  "
            f"train {train_loss:.4f} / {train_top1:.2f}%  "
            f"val {val_metrics['loss']:.4f} / {val_metrics['top1']:.2f}%  "
            f"{epoch_time:.1f}s"
        )

    total_train_time = time.perf_counter() - train_start

    best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_fp32 = evaluate_model(model, test_loader, device, fp16=False)
    test_fp16 = None
    if config.eval_fp16 and device.type == "cuda":
        test_fp16 = evaluate_model(model, test_loader, device, fp16=True)

    metrics = {
        "params": params,
        "epochs": config.epochs,
        "total_train_time_sec": total_train_time,
        "best_epoch": best_epoch,
        "best_val_top1": best_val_top1,
        "test_fp32": test_fp32,
        "test_fp16": test_fp16,
        "checkpoint_path": str(best_checkpoint_path),
        "checkpoint_size_bytes": best_checkpoint_path.stat().st_size,
        "config": config_dict,
        "metadata": metadata,
        "device": str(device),
    }

    with (run_path / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_FIELDS))
        writer.writeheader()
        writer.writerows(history)

    with (run_path / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return metrics
