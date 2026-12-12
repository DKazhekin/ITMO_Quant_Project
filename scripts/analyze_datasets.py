#!/usr/bin/env python3
"""Prepare the project datasets and write summary statistics to JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from itmo_quant.data import compute_cifar100_stats, compute_speech_commands_stats

DATASET_CHOICES = ("all", "cifar100", "speech_commands")
SPLITS = ("train", "val", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or load CIFAR-100 and Speech Commands v2-12, "
        "validate preprocessed tensors, and report summary statistics."
    )
    parser.add_argument("--data-dir", default="./data", help="dataset directory")
    parser.add_argument(
        "--output",
        default="./artifacts/dataset_stats.json",
        help="path of the JSON statistics file",
    )
    parser.add_argument("--seed", type=int, default=42, help="split and sampling seed")
    parser.add_argument(
        "--datasets",
        choices=DATASET_CHOICES,
        default="all",
        help="which datasets to analyze",
    )
    return parser.parse_args(argv)


def validate_stats(name: str, stats: dict[str, Any]) -> None:
    """Fail when a prepared dataset violates the expected invariants."""
    finite = stats.get("finite_check", {})
    if finite.get("nan_count") or finite.get("inf_count"):
        raise RuntimeError(f"{name}: preprocessed samples contain NaN or Inf values")

    expected_shape = stats["image_shape"] if name == "cifar100" else stats["spectrogram_shape"]
    if name == "cifar100" and expected_shape != [3, 32, 32]:
        raise RuntimeError(f"{name}: unexpected image shape {expected_shape}")
    if name == "speech_commands" and expected_shape != [1, 64, 64]:
        raise RuntimeError(f"{name}: unexpected spectrogram shape {expected_shape}")

    for split in SPLITS:
        split_stats = stats["splits"][split]
        if split_stats["size"] <= 0:
            raise RuntimeError(f"{name}: split '{split}' is empty")
        if split_stats.get("nan_count") or split_stats.get("inf_count"):
            raise RuntimeError(f"{name}: split '{split}' contains NaN or Inf values")


def format_shape(shape: list[int]) -> str:
    return "(" + ", ".join(str(value) for value in shape) + ")"


def print_summary(stats: dict[str, Any]) -> None:
    header = f"{'dataset':<16}{'split':<7}{'size':>8}  {'classes':>7}  {'min/max':>9}  shape"
    print(header)
    print("-" * len(header))
    for name in ("cifar100", "speech_commands"):
        if name not in stats:
            continue
        dataset_stats = stats[name]
        shape = dataset_stats.get("image_shape") or dataset_stats["spectrogram_shape"]
        for split in SPLITS:
            split_stats = dataset_stats["splits"][split]
            class_range = f"{split_stats['class_counts_min']}/{split_stats['class_counts_max']}"
            print(
                f"{name:<16}{split:<7}{split_stats['size']:>8}  "
                f"{len(dataset_stats['classes']):>7}  {class_range:>9}  {format_shape(shape)}"
            )

    if "cifar100" in stats:
        cifar = stats["cifar100"]
        mean = ", ".join(f"{value:.4f}" for value in cifar["channel_mean"])
        std = ", ".join(f"{value:.4f}" for value in cifar["channel_std"])
        print(f"\ncifar100 train channel mean: [{mean}]")
        print(f"cifar100 train channel std:  [{std}]")
    if "speech_commands" in stats:
        speech = stats["speech_commands"]
        normalization = speech["normalization"]
        print(
            f"\nspeech_commands log-Mel normalization ({normalization['source_split']} split): "
            f"mean={normalization['mean']:.4f}, std={normalization['std']:.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    stats: dict[str, Any] = {"seed": args.seed}

    try:
        if args.datasets in ("all", "cifar100"):
            stats["cifar100"] = compute_cifar100_stats(data_dir, seed=args.seed)
            validate_stats("cifar100", stats["cifar100"])
        if args.datasets in ("all", "speech_commands"):
            stats["speech_commands"] = compute_speech_commands_stats(data_dir, seed=args.seed)
            validate_stats("speech_commands", stats["speech_commands"])
    except Exception as error:  # noqa: BLE001 - report any preparation failure
        print(f"error: {error}", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print_summary(stats)
    print(f"\nstatistics written to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
