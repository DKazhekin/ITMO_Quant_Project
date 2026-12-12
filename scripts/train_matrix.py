#!/usr/bin/env python3
"""Train W1A1 binary CIFAR-ResNet-18 ablation matrix and evaluate 1-bit PTQ."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from itmo_quant.data import (
    CLASSES_12,
    get_cifar100_dataloaders,
    get_speech_commands_dataloaders,
)
from itmo_quant.models import BINARY_MODES, BinaryCIFARResNet18
from itmo_quant.train import TrainConfig, evaluate_1bit_ptq, set_seed, train_model

DATASET_CHOICES = ("cifar100", "speech_commands", "all")
MATRIX_MODES: tuple[str, ...] = (*BINARY_MODES, "ptq")

DATASET_META: dict[str, dict[str, int]] = {
    "cifar100": {"in_channels": 3, "num_classes": 100},
    "speech_commands": {"in_channels": 1, "num_classes": len(CLASSES_12)},
}

MODE_HYPERPARAMS: dict[str, dict[str, dict[str, Any]]] = {
    "cifar100": {
        "trained": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 150,
            "warmup_epochs": 5,
            "label_smoothing": 0.05,
            "grad_clip_norm": 1.0,
            "use_amp": True,
        },
        "random_frozen_all": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 60,
            "warmup_epochs": 3,
            "label_smoothing": 0.05,
            "grad_clip_norm": None,
            "use_amp": True,
        },
        "random_train_bn": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 60,
            "warmup_epochs": 3,
            "label_smoothing": 0.05,
            "grad_clip_norm": None,
            "use_amp": True,
        },
    },
    "speech_commands": {
        "trained": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 40,
            "warmup_epochs": 3,
            "label_smoothing": 0.05,
            "grad_clip_norm": 1.0,
            "use_amp": True,
        },
        "random_frozen_all": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 30,
            "warmup_epochs": 2,
            "label_smoothing": 0.05,
            "grad_clip_norm": None,
            "use_amp": True,
        },
        "random_train_bn": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 30,
            "warmup_epochs": 2,
            "label_smoothing": 0.05,
            "grad_clip_norm": None,
            "use_amp": True,
        },
    },
}


def parse_modes(raw: str) -> list[str]:
    """Parse ``--modes`` as either ``'all'`` or a comma-separated list of modes."""
    cleaned = raw.strip()
    if cleaned == "all":
        return list(MATRIX_MODES)

    modes: list[str] = []
    for item in cleaned.split(","):
        mode = item.strip()
        if not mode:
            continue
        if mode not in MATRIX_MODES:
            allowed = ", ".join((*MATRIX_MODES, "all"))
            raise argparse.ArgumentTypeError(f"invalid mode {mode!r}; expected one of {allowed}")
        if mode not in modes:
            modes.append(mode)

    if not modes:
        raise argparse.ArgumentTypeError("at least one mode must be specified")
    return modes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the W1A1 binary CIFAR-ResNet-18 training matrix and 1-bit PTQ baseline."
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="all",
        help="dataset to run on",
    )
    parser.add_argument(
        "--modes",
        type=parse_modes,
        default=list(MATRIX_MODES),
        help="comma-separated list of modes (trained,random_frozen_all,random_train_bn,ptq) or 'all'",
    )
    parser.add_argument("--data-dir", default="./data", help="dataset directory")
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="root checkpoint directory; per-run subdirectories are used",
    )
    parser.add_argument("--run-dir", default="./runs", help="root run directory")
    parser.add_argument(
        "--summary-output",
        default="./artifacts/training_matrix_summary.json",
        help="path to write the combined JSON summary",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="optional epoch override applied to all training modes",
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


def build_config(dataset: str, mode: str, args: argparse.Namespace) -> TrainConfig:
    hparams = MODE_HYPERPARAMS[dataset][mode]
    epochs = args.epochs if args.epochs is not None else hparams["epochs"]
    run_id = f"bin_{mode}_{dataset}_seed{args.seed}"
    return TrainConfig(
        epochs=epochs,
        lr=hparams["lr"],
        weight_decay=hparams["weight_decay"],
        optimizer=hparams["optimizer"],
        warmup_epochs=hparams["warmup_epochs"],
        label_smoothing=hparams["label_smoothing"],
        use_amp=hparams["use_amp"],
        grad_clip_norm=hparams["grad_clip_norm"],
        seed=args.seed,
        eval_fp16=False,
        overwrite=args.overwrite,
        checkpoint_dir=Path(args.checkpoint_dir) / run_id,
        run_dir=Path(args.run_dir),
        run_name=run_id,
    )


def load_fp_baseline_metrics(
    run_dir: str | Path,
    dataset: str,
    seed: int,
) -> dict[str, Any] | None:
    metrics_path = Path(run_dir) / f"fp_{dataset}_seed{seed}" / "metrics.json"
    if not metrics_path.is_file():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def run_binary_mode(
    dataset: str,
    mode: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    meta = DATASET_META[dataset]
    config = build_config(dataset, mode, args)
    print(
        f"\n== {dataset} [{mode}]: {meta['num_classes']} classes, "
        f"in_channels={meta['in_channels']}, epochs={config.epochs}, "
        f"optimizer={config.optimizer}, lr={config.lr}, wd={config.weight_decay}, "
        f"device={device}"
    )
    train_loader, val_loader, test_loader = build_loaders(dataset, args)
    set_seed(args.seed)
    model = BinaryCIFARResNet18(
        in_channels=meta["in_channels"],
        num_classes=meta["num_classes"],
        mode=mode,
    )
    metadata = {
        "dataset": dataset,
        "model": "BinaryCIFARResNet18",
        "mode": mode,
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
        on_epoch_train_start=lambda m: m.apply_train_mode_constraints(),
    )


def preflight_validate(
    datasets: list[str],
    modes: list[str],
    args: argparse.Namespace,
) -> None:
    """Validate required inputs and artifact conflicts before starting long runs."""
    if "ptq" in modes:
        missing_ckpts: list[str] = []
        for dataset in datasets:
            fp_ckpt = Path(args.checkpoint_dir) / f"fp_{dataset}_seed{args.seed}" / "best.pt"
            if not fp_ckpt.is_file():
                missing_ckpts.append(str(fp_ckpt))
        if missing_ckpts:
            raise FileNotFoundError(
                "required FP32 checkpoint(s) for PTQ mode not found: " + ", ".join(missing_ckpts)
            )

    if not args.overwrite:
        conflicts: list[str] = []
        for dataset in datasets:
            for mode in modes:
                if mode == "ptq":
                    metrics_path = Path(args.run_dir) / f"ptq_{dataset}_seed{args.seed}" / "metrics.json"
                    if metrics_path.exists():
                        conflicts.append(str(metrics_path))
                else:
                    run_id = f"bin_{mode}_{dataset}_seed{args.seed}"
                    ckpt_path = Path(args.checkpoint_dir) / run_id / "best.pt"
                    metrics_path = Path(args.run_dir) / run_id / "metrics.json"
                    if ckpt_path.exists() or metrics_path.exists():
                        conflicts.append(run_id)
        if conflicts:
            raise FileExistsError(
                "existing run artifacts found (pass --overwrite to replace): "
                + ", ".join(conflicts)
            )


def run_ptq_mode(
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    meta = DATASET_META[dataset]
    fp_ckpt = Path(args.checkpoint_dir) / f"fp_{dataset}_seed{args.seed}" / "best.pt"
    out_dir = Path(args.run_dir) / f"ptq_{dataset}_seed{args.seed}"
    metrics_path = out_dir / "metrics.json"
    if not args.overwrite and metrics_path.exists():
        raise FileExistsError(
            f"output artifacts already exist for run 'ptq_{dataset}_seed{args.seed}' "
            f"({metrics_path}); pass --overwrite to replace them"
        )
    print(f"\n== {dataset} [ptq]: loading FP32 checkpoint {fp_ckpt}, device={device}")
    train_loader, _, test_loader = build_loaders(dataset, args)
    metrics = evaluate_1bit_ptq(
        fp_checkpoint_path=fp_ckpt,
        in_channels=meta["in_channels"],
        num_classes=meta["num_classes"],
        test_loader=test_loader,
        device=device,
        calib_loader=train_loader,
        output_dir=out_dir,
    )
    print(
        f"ptq test loss {metrics['test_fp32']['loss']:.4f} / "
        f"top1 {metrics['test_fp32']['top1']:.2f}% / "
        f"top5 {metrics['test_fp32']['top5']:.2f}% "
        f"(source FP32 top1 {metrics['source_fp32']['top1']:.2f}%)"
    )
    return metrics


def _make_summary_entry(
    dataset: str,
    mode: str,
    metrics: dict[str, Any],
    fp32_top1: float | None,
) -> dict[str, Any]:
    test_top1 = float(metrics["test_fp32"]["top1"])
    drop_vs_fp32 = (fp32_top1 - test_top1) if fp32_top1 is not None else None
    params = metrics.get("params", {})
    return {
        "dataset": dataset,
        "mode": mode,
        "total_params": int(params.get("total", 0)),
        "trainable_params": int(params.get("trainable", 0)),
        "train_time_sec": float(metrics.get("total_train_time_sec", 0.0)),
        "best_val_top1": metrics.get("best_val_top1"),
        "test_top1": test_top1,
        "test_top5": float(metrics["test_fp32"]["top5"]),
        "fp32_test_top1": fp32_top1,
        "drop_vs_fp32_pp": drop_vs_fp32,
        "checkpoint_path": metrics.get("checkpoint_path") or metrics.get("source_checkpoint_path"),
    }


def build_summary(
    datasets: list[str],
    modes: list[str],
    fp_baselines: dict[str, dict[str, Any] | None],
    results: dict[str, dict[str, dict[str, Any]]],
    seed: int,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    structured: dict[str, dict[str, dict[str, Any]]] = {}

    for dataset in datasets:
        structured[dataset] = {}
        fp_metrics = fp_baselines.get(dataset)
        fp32_top1 = float(fp_metrics["test_fp32"]["top1"]) if fp_metrics is not None else None
        if fp_metrics is not None:
            fp_entry = _make_summary_entry(dataset, "fp32", fp_metrics, fp32_top1)
            entries.append(fp_entry)
            structured[dataset]["fp32"] = fp_entry

        for mode in modes:
            mode_metrics = results[dataset][mode]
            entry = _make_summary_entry(dataset, mode, mode_metrics, fp32_top1)
            entries.append(entry)
            structured[dataset][mode] = entry

    return {
        "seed": seed,
        "datasets": datasets,
        "modes": modes,
        "entries": entries,
        "results": structured,
    }


def print_summary_table(entries: list[dict[str, Any]]) -> None:
    header = (
        f"{'dataset':<18}{'mode':<20}{'trainable params':>18}"
        f"{'train time':>13}{'test Top-1':>12}{'drop vs FP32':>14}"
    )
    print("\n" + header)
    print("-" * len(header))
    for entry in entries:
        trainable_str = f"{entry['trainable_params']:,}"
        time_str = f"{entry['train_time_sec']:.1f}s"
        top1_str = f"{entry['test_top1']:.2f}%"
        drop = entry["drop_vs_fp32_pp"]
        drop_str = "n/a" if drop is None else f"{drop:+.2f}pp"
        print(
            f"{entry['dataset']:<18}"
            f"{entry['mode']:<20}"
            f"{trainable_str:>18}"
            f"{time_str:>13}"
            f"{top1_str:>12}"
            f"{drop_str:>14}"
        )


def collect_summary_from_runs(run_dir: str | Path, seed: int) -> dict[str, Any]:
    """Aggregate all completed runs for ``seed`` across both datasets from disk."""
    run_root = Path(run_dir)
    entries: list[dict[str, Any]] = []
    structured: dict[str, dict[str, dict[str, Any]]] = {}
    discovered_datasets: list[str] = []
    discovered_modes: list[str] = []

    for dataset in DATASET_META:
        fp_metrics = load_fp_baseline_metrics(run_root, dataset, seed)
        dataset_modes: dict[str, dict[str, Any]] = {}
        for mode in MATRIX_MODES:
            run_name = (
                f"ptq_{dataset}_seed{seed}"
                if mode == "ptq"
                else f"bin_{mode}_{dataset}_seed{seed}"
            )
            metrics_path = run_root / run_name / "metrics.json"
            if metrics_path.is_file():
                dataset_modes[mode] = json.loads(metrics_path.read_text(encoding="utf-8"))

        if fp_metrics is None and not dataset_modes:
            continue

        discovered_datasets.append(dataset)
        structured[dataset] = {}
        fp32_top1 = float(fp_metrics["test_fp32"]["top1"]) if fp_metrics is not None else None
        if fp_metrics is not None:
            fp_entry = _make_summary_entry(dataset, "fp32", fp_metrics, fp32_top1)
            entries.append(fp_entry)
            structured[dataset]["fp32"] = fp_entry

        for mode, mode_metrics in dataset_modes.items():
            ref_fp32_top1 = fp32_top1
            if mode == "ptq" and "source_fp32" in mode_metrics:
                ref_fp32_top1 = float(mode_metrics["source_fp32"]["top1"])
            entry = _make_summary_entry(dataset, mode, mode_metrics, ref_fp32_top1)
            entries.append(entry)
            structured[dataset][mode] = entry
            if mode not in discovered_modes:
                discovered_modes.append(mode)

    return {
        "seed": seed,
        "datasets": discovered_datasets,
        "modes": discovered_modes,
        "entries": entries,
        "results": structured,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = list(DATASET_META) if args.dataset == "all" else [args.dataset]
    modes: list[str] = args.modes

    try:
        device = resolve_device(args.device)
        preflight_validate(datasets, modes, args)

        for dataset in datasets:
            for mode in modes:
                if mode == "ptq":
                    run_ptq_mode(dataset, args, device)
                else:
                    run_binary_mode(dataset, mode, args, device)

        summary = collect_summary_from_runs(args.run_dir, args.seed)
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        os.replace(tmp_path, summary_path)
    except Exception as error:  # noqa: BLE001 - report any training or evaluation failure
        print(f"error: {error}", file=sys.stderr)
        return 1

    print_summary_table(summary["entries"])
    print(f"\nSummary written to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
