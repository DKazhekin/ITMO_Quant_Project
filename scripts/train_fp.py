#!/usr/bin/env python3
"""Train full-precision CIFAR-ResNet-18 baselines on CIFAR-100 and Speech Commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

from itmo_quant.data import (
    CLASSES_12,
    get_cifar100_dataloaders,
    get_speech_commands_dataloaders,
)
from itmo_quant.models import CIFARResNet18
from itmo_quant.train import TrainConfig, set_seed, train_model

DATASET_CHOICES = ("cifar100", "speech_commands", "all")

DATASET_SETTINGS: dict[str, dict[str, Any]] = {
    "cifar100": {
        "in_channels": 3,
        "num_classes": 100,
        "epochs": 150,
        "optimizer": "sgd",
        "lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "warmup_epochs": 5,
        "label_smoothing": 0.05,
    },
    "speech_commands": {
        "in_channels": 1,
        "num_classes": len(CLASSES_12),
        "epochs": 40,
        "optimizer": "adamw",
        "lr": 1e-3,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "warmup_epochs": 3,
        "label_smoothing": 0.05,
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train full-precision CIFAR-ResNet-18 baselines for CIFAR-100 "
        "and Speech Commands."
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="all",
        help="dataset to train on",
    )
    parser.add_argument("--data-dir", default="./data", help="dataset directory")
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="root checkpoint directory; a per-dataset subdirectory is used",
    )
    parser.add_argument("--run-dir", default="./runs", help="root run directory")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override the number of training epochs for every dataset",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="training batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="data loader workers")
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', 'cuda', or a specific device such as 'cuda:0'",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing checkpoint and run artifacts if present",
    )
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def build_config(dataset: str, args: argparse.Namespace) -> TrainConfig:
    settings = DATASET_SETTINGS[dataset]
    epochs = args.epochs if args.epochs is not None else settings["epochs"]
    run_id = f"fp_{dataset}_seed{args.seed}"
    return TrainConfig(
        epochs=epochs,
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
        optimizer=settings["optimizer"],
        momentum=settings["momentum"],
        warmup_epochs=settings["warmup_epochs"],
        label_smoothing=settings["label_smoothing"],
        seed=args.seed,
        eval_fp16=True,
        overwrite=args.overwrite,
        checkpoint_dir=Path(args.checkpoint_dir) / run_id,
        run_dir=Path(args.run_dir),
        run_name=run_id,
    )


def build_loaders(dataset: str, args: argparse.Namespace) -> tuple[Any, Any, Any]:
    if dataset == "cifar100":
        return get_cifar100_dataloaders(
            args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    return get_speech_commands_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )


def run_dataset(dataset: str, args: argparse.Namespace, device: torch.device) -> dict:
    settings = DATASET_SETTINGS[dataset]
    config = build_config(dataset, args)
    print(
        f"\n== {dataset}: {settings['num_classes']} classes, "
        f"in_channels={settings['in_channels']}, epochs={config.epochs}, "
        f"optimizer={config.optimizer}, lr={config.lr}, device={device}"
    )
    train_loader, val_loader, test_loader = build_loaders(dataset, args)
    set_seed(args.seed)
    model = CIFARResNet18(
        in_channels=settings["in_channels"],
        num_classes=settings["num_classes"],
    )
    metadata = {
        "dataset": dataset,
        "model": "CIFARResNet18",
        "seed": args.seed,
    }
    return train_model(
        model,
        train_loader,
        val_loader,
        test_loader,
        config,
        device,
        extra_metadata=metadata,
    )


def format_accuracy(value: float | None) -> str:
    return "not run" if value is None else f"{value:.2f}%"


def print_summary(results: dict[str, dict]) -> None:
    header = f"{'dataset':<18}{'test FP32':>11}{'test FP16':>11}{'best val':>11}{'checkpoint':>13}"
    print("\n" + header)
    print("-" * len(header))
    for dataset, metrics in results.items():
        size_mb = metrics["checkpoint_size_bytes"] / (1024 * 1024)
        fp16_top1 = metrics["test_fp16"]["top1"] if metrics["test_fp16"] else None
        print(
            f"{dataset:<18}"
            f"{format_accuracy(metrics['test_fp32']['top1']):>11}"
            f"{format_accuracy(fp16_top1):>11}"
            f"{metrics['best_val_top1']:>10.2f}%"
            f"{size_mb:>12.1f}MB"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = (
        list(DATASET_SETTINGS)
        if args.dataset == "all"
        else [args.dataset]
    )

    try:
        device = resolve_device(args.device)
        results = {dataset: run_dataset(dataset, args, device) for dataset in datasets}
    except Exception as error:  # noqa: BLE001 - report any training failure
        print(f"error: {error}", file=sys.stderr)
        return 1

    print_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
