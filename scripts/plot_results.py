#!/usr/bin/env python3
"""Publication-quality figures for FP32, FP16, and W1A1 inference experiments.

Figures are built from the training histories under ``runs/`` and the JSON
summaries under ``artifacts/`` produced by the training, export, and benchmark
scripts. Every figure validates its inputs and reports the exact missing file or
field instead of silently drawing an incomplete chart.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATASET_ORDER: tuple[str, ...] = ("cifar100", "speech_commands")
DATASET_LABELS: dict[str, str] = {
    "cifar100": "CIFAR-100",
    "speech_commands": "Speech Commands v2-12",
}
DATASET_COLORS: dict[str, str] = {
    "cifar100": "#1f4e79",
    "speech_commands": "#c0392b",
}

VARIANT_LABELS: dict[str, str] = {
    "pytorch_fp32": "FP32",
    "pytorch_fp16": "FP16",
    "pytorch_qat": "W1A1 QAT",
    "pytorch_qat_trained": "W1A1 QAT",
    "triton_w1a1_total": "Triton W1A1",
    "triton_w1a1_trained": "Triton W1A1",
    "triton_w1a1_random_train_bn": "Random + Train BN",
    "triton_w1a1_random_frozen_all": "Random + Frozen BN",
    "ptq": "1-bit PTQ",
}
VARIANT_COLORS: dict[str, str] = {
    "FP32": "#1f4e79",
    "FP16": "#2e8b57",
    "W1A1 QAT": "#b03a2e",
    "Triton W1A1": "#d68910",
    "Triton W1A1 Random + Train BN": "#7d3c98",
    "Triton W1A1 Random + Frozen BN": "#138d75",
    "Random + Train BN": "#7d3c98",
    "Random + Frozen BN": "#138d75",
    "1-bit PTQ": "#7f8c8d",
}

TRAINING_CURVES: tuple[tuple[str, str], ...] = (
    ("fp_{dataset}_seed{seed}", "FP32"),
    ("bin_trained_{dataset}_seed{seed}", "W1A1 QAT"),
    ("bin_random_train_bn_{dataset}_seed{seed}", "Random + Train BN"),
    ("bin_random_frozen_all_{dataset}_seed{seed}", "Random + Frozen BN"),
)

MICRO_LAYER_NAMES: tuple[str, ...] = (
    "stage1_32x32_s1",
    "stage2_32x32_s2",
    "stage2_16x16_s1",
    "stage3_16x16_s2",
    "stage3_8x8_s1",
    "stage4_8x8_s2",
    "stage4_4x4_s1",
    "speech_stage1_64x64_s1",
)
MICRO_CORE_LAYERS: tuple[str, ...] = (
    "stage1_32x32_s1",
    "stage2_16x16_s1",
    "stage3_8x8_s1",
    "stage4_4x4_s1",
)
MICRO_VARIANTS: tuple[str, ...] = (
    "pytorch_fp32",
    "pytorch_fp16",
    "pytorch_qat",
    "triton_w1a1_total",
    "triton_w1a1_conv_only",
    "triton_bitpack_only",
)
MICRO_LEFT_VARIANTS: tuple[tuple[str, str], ...] = (
    ("pytorch_fp32", "FP32"),
    ("pytorch_fp16", "FP16"),
    ("pytorch_qat", "W1A1 QAT"),
    ("triton_w1a1_total", "Triton W1A1"),
)
E2E_EXPECTED_VARIANTS: tuple[str, ...] = (
    "pytorch_fp32",
    "pytorch_fp16",
    "pytorch_qat_trained",
    "triton_w1a1_trained",
    "triton_w1a1_random_frozen_all",
    "triton_w1a1_random_train_bn",
)
E2E_PLOT_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("pytorch_fp32", "FP32", "-"),
    ("pytorch_fp16", "FP16", "-"),
    ("pytorch_qat_trained", "W1A1 QAT", "-"),
    ("triton_w1a1_trained", "Triton W1A1", "-"),
    ("triton_w1a1_random_train_bn", "Triton W1A1 Random + Train BN", "--"),
    ("triton_w1a1_random_frozen_all", "Triton W1A1 Random + Frozen BN", "--"),
)
QUALITY_VARIANTS: tuple[str, ...] = (
    "pytorch_fp32",
    "pytorch_fp16",
    "pytorch_qat_trained",
    "triton_w1a1_trained",
    "triton_w1a1_random_frozen_all",
    "triton_w1a1_random_train_bn",
)
QUALITY_MARKERS: dict[str, str] = {
    "pytorch_fp32": "o",
    "pytorch_fp16": "s",
    "pytorch_qat_trained": "D",
    "triton_w1a1_trained": "^",
    "triton_w1a1_random_frozen_all": "P",
    "triton_w1a1_random_train_bn": "v",
}
QUALITY_ANNOTATION_OFFSETS: dict[str, tuple[int, int]] = {
    "pytorch_fp32": (8, 4),
    "pytorch_fp16": (8, -4),
    "pytorch_qat_trained": (8, 4),
    "triton_w1a1_trained": (8, -4),
    "triton_w1a1_random_frozen_all": (8, 4),
    "triton_w1a1_random_train_bn": (8, -4),
}
DATASET_ANNOTATION_DY: dict[str, int] = {
    "cifar100": 9,
    "speech_commands": -11,
}
LABEL_OFFSET_CANDIDATES: tuple[tuple[int, int], ...] = tuple(
    (dx, dy)
    for dy in (6, 18, -14, -26, 30, -38, 42, -50, 54, -62, 66, -74)
    for dx in (8, -8)
)


# ---------------------------------------------------------------------------
# Command line and shared helpers
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render training curves, accuracy ablations, layer microbenchmarks, and "
            "quality/efficiency trade-offs into PNG figures."
        )
    )
    parser.add_argument("--run-dir", default="./runs", help="root run directory with histories")
    parser.add_argument(
        "--artifacts-dir",
        default="./artifacts",
        help="directory with training/evaluation/benchmark summaries",
    )
    parser.add_argument(
        "--output-dir",
        default="./docs/figures",
        help="directory where PNG figures are written",
    )
    parser.add_argument("--seed", type=int, default=42, help="run seed used in run names")
    parser.add_argument("--dpi", type=int, default=200, help="output figure resolution")
    return parser.parse_args(argv)


def _require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def _load_json(path: Path, description: str) -> Any:
    _require_file(path, description)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{description} is not valid JSON ({path}): {error}") from error


def _load_history(path: Path, description: str) -> dict[str, list[float]]:
    _require_file(path, description)
    columns: dict[str, list[float]] = {"epoch": [], "val_top1": [], "train_loss": []}
    max_epoch = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{description} has no header row: {path}")
        missing = [name for name in columns if name not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{description} is missing column(s) {missing}: {path}"
            )
        for row in reader:
            epoch = int(row["epoch"])
            if epoch <= max_epoch:
                raise ValueError(f"{description} has non-increasing epochs: {path}")
            max_epoch = epoch
            columns["epoch"].append(float(epoch))
            columns["val_top1"].append(float(row["val_top1"]))
            columns["train_loss"].append(float(row["train_loss"]))
    if not columns["epoch"]:
        raise ValueError(f"{description} contains no rows: {path}")
    return columns


def _variant_label(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant)


def _variant_color(label: str) -> str:
    return VARIANT_COLORS.get(label, "#4d4d4d")


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#4d4d4d",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#dcdcdc",
            "grid.linewidth": 0.7,
            "legend.fontsize": 8.5,
            "legend.framealpha": 0.92,
            "legend.frameon": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    try:
        fig.savefig(path, dpi=dpi)
    finally:
        plt.close(fig)


def _load_snapshot(path: Path, description: str, expected_seed: int) -> dict[str, Any]:
    """Load a summary and reject it when its recorded seed does not match ``--seed``."""
    payload = _load_json(path, description)
    if not isinstance(payload, dict):
        raise TypeError(f"{description} must be a JSON object: {path}")
    seed = payload.get("seed")
    if seed is None:
        metadata_block = payload.get("metadata")
        if isinstance(metadata_block, dict):
            seed = metadata_block.get("seed")
    if seed is None:
        raise ValueError(
            f"{description} has no seed field; cannot verify that it matches --seed {expected_seed}"
        )
    if int(seed) != expected_seed:
        raise ValueError(
            f"{description} was produced with seed {seed}, expected --seed {expected_seed}"
        )
    return payload


def _metrics_seed(metrics: dict[str, Any]) -> int | None:
    config = metrics.get("config")
    if isinstance(config, dict) and config.get("seed") is not None:
        return int(config["seed"])
    metadata_block = metrics.get("metadata")
    if isinstance(metadata_block, dict) and metadata_block.get("seed") is not None:
        return int(metadata_block["seed"])
    return None


def _validate_metrics_seed(
    metrics: dict[str, Any],
    description: str,
    expected_seed: int,
) -> None:
    seed = _metrics_seed(metrics)
    if seed is None:
        raise ValueError(
            f"{description} has no seed field; cannot verify that it matches --seed {expected_seed}"
        )
    if seed != expected_seed:
        raise ValueError(
            f"{description} was produced with seed {seed}, expected --seed {expected_seed}"
        )


def _fp_metrics(args: argparse.Namespace, dataset: str) -> dict[str, Any]:
    path = Path(args.run_dir) / f"fp_{dataset}_seed{args.seed}" / "metrics.json"
    description = f"FP32 metrics for {DATASET_LABELS[dataset]}"
    metrics = _load_json(path, description)
    _validate_metrics_seed(metrics, description, args.seed)
    return metrics


def _triton_results(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    summary = _load_snapshot(
        Path(args.artifacts_dir) / "triton_eval_summary.json",
        "Triton export/evaluation summary",
        args.seed,
    )
    if summary.get("skip_eval") is True:
        raise ValueError(
            "triton_eval_summary.json was produced with --skip-eval and has no accuracies"
        )
    results = summary.get("results")
    if isinstance(results, dict) and results:
        for dataset, modes in results.items():
            if not isinstance(modes, dict):
                raise TypeError(
                    f"triton_eval_summary.json has malformed results for {dataset!r}"
                )
            for mode, entry in modes.items():
                if not isinstance(entry, dict):
                    continue
                entry_seed = entry.get("eval_seed")
                if entry_seed is None:
                    entry_seed = entry.get("checkpoint_seed")
                if entry_seed is None:
                    entry_seed = entry.get("seed")
                if entry_seed is not None and int(entry_seed) != args.seed:
                    raise ValueError(
                        f"triton_eval_summary.json entry {dataset}/{mode} was produced with "
                        f"seed {entry_seed}, expected --seed {args.seed}"
                    )
        return results
    rebuilt: dict[str, dict[str, Any]] = {}
    for entry in summary.get("entries", []) or []:
        if isinstance(entry, dict):
            dataset = str(entry.get("dataset") or "unknown")
            mode = str(entry.get("mode") or "unknown")
            rebuilt.setdefault(dataset, {})[mode] = entry
    if not rebuilt:
        raise ValueError("triton_eval_summary.json contains no evaluation entries")
    return rebuilt


def _triton_top1(
    triton_results: dict[str, dict[str, Any]],
    dataset: str,
    mode: str,
) -> float:
    entry = triton_results.get(dataset, {}).get(mode)
    if not isinstance(entry, dict):
        raise TypeError(
            f"triton_eval_summary.json has no entry for dataset={dataset!r}, mode={mode!r}"
        )
    top1 = ((entry.get("eval") or {}).get("triton_w1a1") or {}).get("top1")
    if top1 is None:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} has no Triton W1A1 accuracy"
        )
    return float(top1)


def _matrix_results(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    summary = _load_snapshot(
        Path(args.artifacts_dir) / "training_matrix_summary.json",
        "training matrix summary",
        args.seed,
    )
    results = summary.get("results")
    if not isinstance(results, dict):
        raise TypeError("training_matrix_summary.json has no 'results' mapping")
    return results


def _matrix_top1(
    matrix_results: dict[str, dict[str, Any]],
    dataset: str,
    mode: str,
) -> float | None:
    entry = matrix_results.get(dataset, {}).get(mode)
    if isinstance(entry, dict) and entry.get("test_top1") is not None:
        return float(entry["test_top1"])
    return None


def _ptq_top1(
    args: argparse.Namespace,
    dataset: str,
    matrix_results: dict[str, dict[str, Any]],
) -> float | None:
    from_matrix = _matrix_top1(matrix_results, dataset, "ptq")
    if from_matrix is not None:
        return from_matrix
    path = Path(args.run_dir) / f"ptq_{dataset}_seed{args.seed}" / "metrics.json"
    if not path.is_file():
        return None
    description = f"PTQ metrics for {DATASET_LABELS[dataset]}"
    metrics = _load_json(path, description)
    _validate_metrics_seed(metrics, description, args.seed)
    return float(metrics["test_fp32"]["top1"])


def _declared_batch_sizes(payload: dict[str, Any], description: str) -> list[int]:
    declared = payload.get("batch_sizes")
    if not isinstance(declared, list) or not declared:
        raise ValueError(f"{description} has no 'batch_sizes' list")
    sizes = sorted({int(value) for value in declared})
    if not sizes:
        raise ValueError(f"{description} declares no batch sizes")
    return sizes


def _e2e_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[int]]:
    description = "end-to-end benchmark summary"
    payload = _load_snapshot(
        Path(args.artifacts_dir) / "e2e_benchmark_summary.json",
        description,
        args.seed,
    )
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("e2e_benchmark_summary.json contains no benchmark rows")
    return rows, _declared_batch_sizes(payload, description)


def _microbench_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[int]]:
    description = "layer microbenchmark summary"
    payload = _load_snapshot(
        Path(args.artifacts_dir) / "microbench_layers.json",
        description,
        args.seed,
    )
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("microbench_layers.json contains no benchmark rows")
    return rows, _declared_batch_sizes(payload, description)


def _require_datasets(available: Sequence[str], figure: str) -> None:
    missing = [DATASET_LABELS[name] for name in DATASET_ORDER if name not in available]
    if missing:
        raise ValueError(f"{figure}: no data for {', '.join(missing)}")


def _missing_rows_message(figure: str, missing: Sequence[str], total: int) -> str:
    shown = "; ".join(missing[:12])
    suffix = f" (+{len(missing) - 12} more)" if len(missing) > 12 else ""
    return f"{figure}: incomplete benchmark rows ({len(missing)} of {total} missing): {shown}{suffix}"


def _validate_e2e_rows(
    rows: Sequence[dict[str, Any]],
    declared_batch_sizes: Sequence[int],
    figure: str,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Require the complete, duplicate-free dataset x batch x variant grid."""
    declared = sorted({int(value) for value in declared_batch_sizes})
    index: dict[tuple[str, int, str], dict[str, Any]] = {}
    duplicates: list[tuple[str, int, str]] = []
    batches: dict[str, set[int]] = {dataset: set() for dataset in DATASET_ORDER}
    for row in rows:
        try:
            key = (str(row["dataset"]), int(row["batch_size"]), str(row["variant"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{figure}: malformed end-to-end row {row!r}") from error
        if key in index:
            duplicates.append(key)
        index[key] = row
        if key[0] in batches:
            batches[key[0]].add(key[1])
    if duplicates:
        raise ValueError(f"{figure}: duplicate end-to-end rows: {duplicates[:5]}")

    _require_datasets({key[0] for key in index}, figure)
    for dataset in DATASET_ORDER:
        observed = batches[dataset]
        missing_batches = sorted(set(declared) - observed)
        extra_batches = sorted(observed - set(declared))
        if missing_batches or extra_batches:
            details = []
            if missing_batches:
                details.append(f"missing {missing_batches}")
            if extra_batches:
                details.append(f"undeclared {extra_batches}")
            raise ValueError(
                f"{figure}: {dataset} batch sizes do not match payload['batch_sizes']: "
                + "; ".join(details)
            )

    missing: list[str] = []
    total = 0
    for dataset in DATASET_ORDER:
        for batch_size in declared:
            for variant in E2E_EXPECTED_VARIANTS:
                total += 1
                if (dataset, batch_size, variant) not in index:
                    missing.append(f"{dataset}/B={batch_size}/{variant}")
    if missing:
        raise ValueError(_missing_rows_message(figure, missing, total))
    return index


def _validate_microbench_rows(
    rows: Sequence[dict[str, Any]],
    declared_batch_sizes: Sequence[int],
    figure: str,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Require the complete, duplicate-free layer x batch x variant grid."""
    declared = sorted({int(value) for value in declared_batch_sizes})
    index: dict[tuple[str, int, str], dict[str, Any]] = {}
    duplicates: list[tuple[str, int, str]] = []
    batches: set[int] = set()
    layers: set[str] = set()
    for row in rows:
        try:
            key = (str(row["layer"]), int(row["batch_size"]), str(row["variant"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{figure}: malformed microbenchmark row {row!r}") from error
        if key in index:
            duplicates.append(key)
        index[key] = row
        batches.add(key[1])
        layers.add(key[0])
    if duplicates:
        raise ValueError(f"{figure}: duplicate microbenchmark rows: {duplicates[:5]}")

    expected_layers = set(MICRO_LAYER_NAMES)
    unknown = sorted(layers - expected_layers)
    absent = sorted(expected_layers - layers)
    if unknown:
        raise ValueError(f"{figure}: unexpected layers in microbenchmark rows: {', '.join(unknown)}")
    if absent:
        raise ValueError(f"{figure}: missing microbenchmark layers: {', '.join(absent)}")

    missing_batches = sorted(set(declared) - batches)
    extra_batches = sorted(batches - set(declared))
    if missing_batches or extra_batches:
        details = []
        if missing_batches:
            details.append(f"missing {missing_batches}")
        if extra_batches:
            details.append(f"undeclared {extra_batches}")
        raise ValueError(
            f"{figure}: batch sizes do not match payload['batch_sizes']: " + "; ".join(details)
        )

    missing: list[str] = []
    total = 0
    for layer in MICRO_LAYER_NAMES:
        for batch_size in declared:
            for variant in MICRO_VARIANTS:
                total += 1
                if (layer, batch_size, variant) not in index:
                    missing.append(f"{layer}/B={batch_size}/{variant}")
    if missing:
        raise ValueError(_missing_rows_message(figure, missing, total))
    return index


# ---------------------------------------------------------------------------
# Figure 1: training curves
# ---------------------------------------------------------------------------


def figure_training_curves(args: argparse.Namespace, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    run_dir = Path(args.run_dir)
    legend_handles: list[Line2D] = []

    for row_index, dataset in enumerate(DATASET_ORDER):
        for column_index, metric in enumerate(("val_top1", "train_loss")):
            axis = axes[row_index][column_index]
            for run_template, label in TRAINING_CURVES:
                run_name = run_template.format(dataset=dataset, seed=args.seed)
                history = _load_history(
                    run_dir / run_name / "history.csv",
                    f"training history for {label} on {DATASET_LABELS[dataset]}",
                )
                color = _variant_color(label)
                (line,) = axis.plot(
                    history["epoch"],
                    history[metric],
                    color=color,
                    linewidth=1.7,
                    label=label,
                )
                if row_index == 0 and column_index == 0:
                    legend_handles.append(line)

            metric_title = (
                "валидационная точность Top-1"
                if metric == "val_top1"
                else "потери на обучении"
            )
            axis.set_title(f"{DATASET_LABELS[dataset]} — {metric_title}")
            axis.set_xlabel("Эпоха")
            axis.set_ylabel("Точность Top-1, %" if metric == "val_top1" else "Потери")
            axis.grid(True, which="major")

    fig.suptitle("Кривые обучения: FP32 и W1A1", fontsize=14, fontweight="bold")
    fig.legend(
        handles=legend_handles,
        labels=[line.get_label() for line in legend_handles],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.96))
    _save(fig, output_path, args.dpi)


# ---------------------------------------------------------------------------
# Figure 2: test accuracy ablation
# ---------------------------------------------------------------------------


def _ablation_accuracies(
    args: argparse.Namespace,
) -> dict[str, list[tuple[str, float]]]:
    matrix = _matrix_results(args)
    triton_results = _triton_results(args)
    accuracies: dict[str, list[tuple[str, float]]] = {}

    for dataset in DATASET_ORDER:
        metrics = _fp_metrics(args, dataset)
        fp16 = metrics.get("test_fp16")
        if not isinstance(fp16, dict) or fp16.get("top1") is None:
            raise ValueError(
                f"FP16 accuracy is missing from FP32 metrics for {DATASET_LABELS[dataset]}"
            )
        qat_top1 = _matrix_top1(matrix, dataset, "trained")
        if qat_top1 is None:
            raise ValueError(
                f"training_matrix_summary.json has no trained QAT accuracy for "
                f"{DATASET_LABELS[dataset]}"
            )
        rows: list[tuple[str, float]] = [
            ("FP32", float(metrics["test_fp32"]["top1"])),
            ("FP16", float(fp16["top1"])),
            ("W1A1 QAT", qat_top1),
            ("Triton W1A1", _triton_top1(triton_results, dataset, "trained")),
            (
                "Random + Train BN",
                _triton_top1(triton_results, dataset, "random_train_bn"),
            ),
            (
                "Random + Frozen BN",
                _triton_top1(triton_results, dataset, "random_frozen_all"),
            ),
        ]
        ptq_top1 = _ptq_top1(args, dataset, matrix)
        if ptq_top1 is not None:
            rows.append(("1-bit PTQ", ptq_top1))
        accuracies[dataset] = rows
    return accuracies


def figure_ablation_accuracy(args: argparse.Namespace, output_path: Path) -> None:
    accuracies = _ablation_accuracies(args)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))

    for axis, dataset in zip(axes, DATASET_ORDER, strict=True):
        entries = accuracies[dataset]
        labels = [label for label, _value in entries]
        values = [value for _label, value in entries]
        positions = np.arange(len(entries))
        colors = [_variant_color(label) for label in labels]
        bars = axis.bar(positions, values, color=colors, width=0.68, edgecolor="white")
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        axis.set_ylim(0, min(100.0, max(values) + 12.0))
        axis.set_ylabel("Точность Top-1, %")
        axis.set_title(DATASET_LABELS[dataset])
        axis.set_xlabel("Модель")
        axis.grid(True, axis="y")

    fig.suptitle(
        "Точность Top-1 на тестовой выборке: FP32, FP16 и 1-битные варианты",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save(fig, output_path, args.dpi)


# ---------------------------------------------------------------------------
# Figure 3: layer microbenchmarks
# ---------------------------------------------------------------------------


def figure_microbench_layers(args: argparse.Namespace, output_path: Path) -> None:
    rows, batch_sizes = _microbench_rows(args)
    index = _validate_microbench_rows(rows, batch_sizes, "layer microbenchmark figure")
    if 32 not in batch_sizes:
        raise ValueError("layer microbenchmark figure: payload declares no B=32")

    fig, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(14.0, 5.6))
    legend_handles: list[Line2D] = []

    for variant, label in MICRO_LEFT_VARIANTS:
        channels = [
            int(index[(layer, 32, variant)]["out_channels"]) for layer in MICRO_CORE_LAYERS
        ]
        latencies = [float(index[(layer, 32, variant)]["p50_ms"]) for layer in MICRO_CORE_LAYERS]
        (line,) = left_axis.plot(
            channels,
            latencies,
            marker="o",
            markersize=5,
            linewidth=1.8,
            color=_variant_color(label),
            label=label,
        )
        legend_handles.append(line)

    left_axis.set_yscale("log")
    left_axis.set_xscale("log", base=2)
    left_axis.set_xticks([64, 128, 256, 512])
    left_axis.set_xticklabels(["64", "128", "256", "512"])
    left_axis.set_xlabel("Число выходных каналов (C)")
    left_axis.set_ylabel("Задержка, мс (лог. шкала)")
    left_axis.set_title("Задержка слоя при B=32")
    left_axis.grid(True, which="both", alpha=0.6)
    left_axis.legend(loc="upper left")

    bitpack_means: list[float] = []
    conv_means: list[float] = []
    for batch_size in batch_sizes:
        bitpack_values = [
            float(row["p50_ms"])
            for row in rows
            if int(row["batch_size"]) == batch_size and row["variant"] == "triton_bitpack_only"
        ]
        conv_values = [
            float(row["p50_ms"])
            for row in rows
            if int(row["batch_size"]) == batch_size
            and row["variant"] == "triton_w1a1_conv_only"
        ]
        bitpack_means.append(float(np.mean(bitpack_values)))
        conv_means.append(float(np.mean(conv_values)))

    positions = np.arange(len(batch_sizes))
    bar_width = 0.36
    bitpack_bars = right_axis.bar(
        positions - bar_width / 2.0,
        bitpack_means,
        width=bar_width,
        color="#f4c542",
        edgecolor="white",
        label="Битовая упаковка (bitpack)",
    )
    conv_bars = right_axis.bar(
        positions + bar_width / 2.0,
        conv_means,
        width=bar_width,
        color="#d68910",
        edgecolor="white",
        label="Неявный GEMM (implicit GEMM)",
    )
    for bar, value in zip([*bitpack_bars, *conv_bars], [*bitpack_means, *conv_means], strict=True):
        right_axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    right_axis.set_yscale("log")
    right_axis.set_xticks(positions)
    right_axis.set_xticklabels([str(batch_size) for batch_size in batch_sizes])
    right_axis.set_xlabel("Размер батча (B)")
    right_axis.set_ylabel("Задержка, мс (среднее по слоям, лог. шкала)")
    right_axis.set_title("Разбиение задержки Triton W1A1")
    right_axis.grid(True, axis="y", which="both", alpha=0.6)
    right_axis.legend(loc="upper left")

    fig.suptitle("Микробенчмарки слоёв W1A1", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    _save(fig, output_path, args.dpi)


# ---------------------------------------------------------------------------
# Figure 4: end-to-end latency and throughput
# ---------------------------------------------------------------------------


def figure_e2e_latency_throughput(args: argparse.Namespace, output_path: Path) -> None:
    rows, batch_sizes = _e2e_rows(args)
    index = _validate_e2e_rows(rows, batch_sizes, "end-to-end latency figure")

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), sharex=True)
    legend_handles: list[Line2D] = []

    for row_index, dataset in enumerate(DATASET_ORDER):
        for column_index, metric in enumerate(("p50_ms", "throughput_sps")):
            axis = axes[row_index][column_index]
            for variant, label, line_style in E2E_PLOT_VARIANTS:
                x_values = []
                y_values = []
                for batch_size in batch_sizes:
                    row = index[(dataset, batch_size, variant)]
                    x_values.append(batch_size)
                    y_values.append(float(row[metric]))
                (line,) = axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    markersize=5,
                    linewidth=1.8 if line_style == "-" else 1.2,
                    linestyle=line_style,
                    color=_variant_color(label),
                    label=label,
                )
                if row_index == 0 and column_index == 0:
                    legend_handles.append(line)

            metric_title = "задержка" if metric == "p50_ms" else "пропускная способность"
            axis.set_title(f"{DATASET_LABELS[dataset]} — {metric_title}")
            axis.set_xlabel("Размер батча (B)")
            axis.set_xscale("log", base=2)
            axis.set_xticks(batch_sizes)
            axis.set_xticklabels([str(batch_size) for batch_size in batch_sizes])
            if metric == "p50_ms":
                axis.set_yscale("log")
                axis.set_ylabel("Задержка, мс (лог. шкала)")
            else:
                axis.set_ylabel("Пропускная способность, сэмплов/с")
            axis.grid(True, which="both", alpha=0.6)

    fig.suptitle(
        "Сквозной инференс: задержка и пропускная способность",
        fontsize=14,
        fontweight="bold",
    )
    fig.legend(
        handles=legend_handles,
        labels=[line.get_label() for line in legend_handles],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.05),
        fontsize=8.5,
    )
    fig.text(
        0.5,
        0.012,
        "Случайные Triton-варианты: идентичная архитектура и упаковка весов, "
        "сопоставимая задержка; различается только точность.",
        ha="center",
        fontsize=8,
        color="#4d4d4d",
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.96))
    _save(fig, output_path, args.dpi)


# ---------------------------------------------------------------------------
# Figure 5: quality versus efficiency
# ---------------------------------------------------------------------------


def _boxes_overlap(first: Any, second: Any, tolerance: float = 1.0) -> bool:
    overlap_width = min(first.x1, second.x1) - max(first.x0, second.x0)
    overlap_height = min(first.y1, second.y1) - max(first.y0, second.y0)
    return overlap_width > tolerance and overlap_height > tolerance


def _place_annotations(axis: Any, annotations: Sequence[Any]) -> None:
    """Move labels to non-overlapping offsets, then refine crowded labels."""
    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axes_bbox = axis.get_window_extent(renderer)
    padding = 12.0
    left = axes_bbox.x0 - padding
    right = axes_bbox.x1 + padding
    bottom = axes_bbox.y0 - padding
    top = axes_bbox.y1 + padding

    preferred = {annotation: tuple(annotation.get_position()) for annotation in annotations}

    def candidates_for(annotation: Any) -> list[tuple[int, int]]:
        chosen = preferred[annotation]
        ordered = [chosen]
        ordered.extend(offset for offset in LABEL_OFFSET_CANDIDATES if offset != chosen)
        return ordered

    def apply(annotation: Any, offset: tuple[int, int]) -> Any:
        annotation.set_position(offset)
        annotation.set_horizontalalignment("left" if offset[0] >= 0 else "right")
        return annotation.get_window_extent(renderer)

    def fits(box: Any) -> bool:
        return box.x0 >= left and box.x1 <= right and box.y0 >= bottom and box.y1 <= top

    def try_offset(
        annotation: Any,
        offset: tuple[int, int],
        obstacles: Sequence[Any],
    ) -> Any | None:
        box = apply(annotation, offset)
        if not fits(box):
            return None
        if any(_boxes_overlap(box, other) for other in obstacles):
            return None
        return box

    offsets: dict[Any, tuple[int, int]] = {}
    boxes: dict[Any, Any] = {}
    for annotation in annotations:
        chosen_offset: tuple[int, int] | None = None
        chosen_box: Any | None = None
        for offset in candidates_for(annotation):
            box = try_offset(annotation, offset, list(boxes.values()))
            if box is not None:
                chosen_offset, chosen_box = offset, box
                break
        if chosen_offset is None or chosen_box is None:
            chosen_offset = preferred[annotation]
            chosen_box = apply(annotation, chosen_offset)
        offsets[annotation] = chosen_offset
        boxes[annotation] = chosen_box

    for _ in range(8):
        moved = False
        for annotation in annotations:
            others = [box for owner, box in boxes.items() if owner is not annotation]
            if not any(_boxes_overlap(boxes[annotation], other) for other in others):
                continue
            for offset in candidates_for(annotation):
                box = try_offset(annotation, offset, others)
                if box is not None:
                    offsets[annotation] = offset
                    boxes[annotation] = box
                    moved = True
                    break
            else:
                apply(annotation, offsets[annotation])
        if not moved:
            break


def annotation_overlap_count(figure: plt.Figure, axes: Sequence[Any]) -> int:
    """Count pairwise overlaps between annotation labels on the given axes."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes: list[Any] = []
    for axis in axes:
        for text in axis.texts:
            if text.get_text().strip():
                boxes.append(text.get_window_extent(renderer))
    overlaps = 0
    for index, first in enumerate(boxes):
        for second in boxes[index + 1 :]:
            if _boxes_overlap(first, second):
                overlaps += 1
    return overlaps


def _build_quality_figure(
    args: argparse.Namespace,
) -> tuple[plt.Figure, list[Any]]:
    rows, batch_sizes = _e2e_rows(args)
    index = _validate_e2e_rows(rows, batch_sizes, "quality/efficiency figure")
    for dataset in DATASET_ORDER:
        for batch_size in (1, 32):
            if batch_size not in batch_sizes:
                raise ValueError(
                    "quality/efficiency figure: payload['batch_sizes'] must include "
                    f"B={batch_size}"
                )
            for variant in QUALITY_VARIANTS:
                if (dataset, batch_size, variant) not in index:
                    raise ValueError(
                        "quality/efficiency figure: missing "
                        f"{DATASET_LABELS[dataset]}/B={batch_size}/{variant}"
                    )

    fig, (size_axis, latency_axis) = plt.subplots(1, 2, figsize=(16.5, 6.8))
    size_annotations: list[Any] = []
    latency_annotations: list[Any] = []

    for dataset in DATASET_ORDER:
        color = DATASET_COLORS[dataset]
        for variant in QUALITY_VARIANTS:
            row = index[(dataset, 1, variant)]
            marker = QUALITY_MARKERS[variant]
            label = _variant_label(variant)
            size_axis.scatter(
                float(row["checkpoint_size_mb"]),
                float(row["test_top1"]),
                marker=marker,
                s=52,
                facecolors=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
            offset_x, offset_y = QUALITY_ANNOTATION_OFFSETS[variant]
            size_annotations.append(
                size_axis.annotate(
                    label,
                    (float(row["checkpoint_size_mb"]), float(row["test_top1"])),
                    textcoords="offset points",
                    xytext=(offset_x, offset_y + DATASET_ANNOTATION_DY[dataset]),
                    fontsize=6.8,
                    color=color,
                )
            )

            latency_one = index[(dataset, 1, variant)]
            latency_thirty_two = index[(dataset, 32, variant)]
            x_values = [float(latency_one["p50_ms"]), float(latency_thirty_two["p50_ms"])]
            y_value = float(row["test_top1"])
            latency_axis.plot(
                x_values,
                [y_value, y_value],
                color=color,
                linewidth=1.1,
                linestyle="--",
                alpha=0.75,
                zorder=2,
            )
            latency_axis.scatter(
                x_values[0],
                y_value,
                marker=marker,
                s=48,
                facecolors="white",
                edgecolors=color,
                linewidths=1.1,
                zorder=3,
            )
            latency_axis.scatter(
                x_values[1],
                y_value,
                marker=marker,
                s=52,
                facecolors=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
            offset_x, offset_y = QUALITY_ANNOTATION_OFFSETS[variant]
            latency_annotations.append(
                latency_axis.annotate(
                    label,
                    (x_values[1], y_value),
                    textcoords="offset points",
                    xytext=(offset_x, offset_y + DATASET_ANNOTATION_DY[dataset]),
                    fontsize=6.8,
                    color=color,
                )
            )

    size_axis.set_xscale("log")
    size_axis.set_xlabel("Размер чекпоинта, МБ (лог. шкала)")
    size_axis.set_ylabel("Точность Top-1, %")
    size_axis.set_title("Точность против размера чекпоинта")
    size_axis.grid(True, which="both", alpha=0.6)

    latency_axis.set_xscale("log")
    latency_axis.set_xlabel("Задержка инференса, мс (лог. шкала)")
    latency_axis.set_ylabel("Точность Top-1, %")
    latency_axis.set_title("Точность против задержки (B=1 и B=32)")
    latency_axis.grid(True, which="both", alpha=0.6)

    dataset_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=7,
            markerfacecolor=DATASET_COLORS[dataset],
            markeredgecolor="white",
            label=DATASET_LABELS[dataset],
        )
        for dataset in DATASET_ORDER
    ]
    variant_handles = [
        Line2D(
            [0],
            [0],
            marker=QUALITY_MARKERS[variant],
            linestyle="",
            markersize=7,
            markerfacecolor="#8c8c8c",
            markeredgecolor="white",
            label=_variant_label(variant),
        )
        for variant in QUALITY_VARIANTS
    ]
    batch_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor="#4d4d4d",
            label="B=1 (контур)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=7,
            markerfacecolor="#4d4d4d",
            markeredgecolor="#4d4d4d",
            label="B=32 (заливка)",
        ),
    ]
    fig.legend(
        handles=[*dataset_handles, *variant_handles, *batch_handles],
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.03),
        fontsize=8.5,
    )
    fig.text(
        0.5,
        -0.075,
        "FP16: веса .half() из FP32-чекпоинта, сохранённые в отдельный файл "
        "fp16_<dataset>_seed<seed>.pt; размер по оси X — фактический размер файла на диске.",
        ha="center",
        fontsize=8,
        color="#4d4d4d",
    )
    fig.suptitle("Качество против эффективности", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.94))
    _place_annotations(size_axis, size_annotations)
    _place_annotations(latency_axis, latency_annotations)
    return fig, [size_axis, latency_axis]


def figure_quality_vs_efficiency(args: argparse.Namespace, output_path: Path) -> None:
    fig, axes = _build_quality_figure(args)
    overlaps = annotation_overlap_count(fig, axes)
    if overlaps:
        plt.close(fig)
        raise ValueError(
            f"quality/efficiency figure: {overlaps} annotation label pair(s) still overlap"
        )
    _save(fig, output_path, args.dpi)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

FIGURES: tuple[tuple[str, Any], ...] = (
    ("training_curves.png", figure_training_curves),
    ("ablation_accuracy.png", figure_ablation_accuracy),
    ("microbench_layers.png", figure_microbench_layers),
    ("e2e_latency_throughput.png", figure_e2e_latency_throughput),
    ("quality_vs_efficiency.png", figure_quality_vs_efficiency),
)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi < 50:
        print(f"error: --dpi must be at least 50, got {args.dpi}", file=sys.stderr)
        return 1

    _style()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    failures = 0
    for filename, builder in FIGURES:
        output_path = output_dir / filename
        try:
            builder(args, output_path)
        except Exception as error:  # noqa: BLE001 - keep rendering the remaining figures
            failures += 1
            print(f"error: {filename}: {error}", file=sys.stderr)
        else:
            written.append(output_path)
            print(f"wrote {output_path}")

    if failures:
        print(
            f"{failures} of {len(FIGURES)} figures could not be rendered",
            file=sys.stderr,
        )
        return 1
    print(f"\nAll {len(written)} figures written to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
