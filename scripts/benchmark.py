#!/usr/bin/env python3
"""GPU profiling benchmark for FP32, FP16, and W1A1 CIFAR-ResNet-18 inference.

The script has two suites:

* ``micro`` measures individual 3x3 convolution + BatchNorm layers that appear
  in the CIFAR-ResNet-18 stages, comparing PyTorch FP32, true FP16, the QAT
  FP32 emulation, and the Triton W1A1 bit-packing / implicit-GEMM path.
* ``e2e`` benchmarks whole trained models loaded from real checkpoints and
  joins every timing row with the measured test accuracy, parameter count,
  checkpoint size, and compression metrics of that model.

Latency statistics come from CUDA events; TF32 is disabled for every FP32 and
QAT measurement so those rows report genuine IEEE FP32 numbers.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager, nullcontext
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from itmo_quant.models import BinaryCIFARResNet18, BinaryConv2d, CIFARResNet18
from itmo_quant.train import evaluate_model
from itmo_quant.triton_kernels import (
    TritonBinaryResNet18,
    bin_conv_implicit_gemm,
    load_qat_model_from_checkpoint,
    pack_activations_triton,
    pack_binary_weights,
)

DATASET_CHOICES = ("cifar100", "speech_commands", "all")
SUITE_CHOICES = ("all", "micro", "e2e")

# (name, in_channels, out_channels, height, width, stride)
MICRO_LAYER_SHAPES: tuple[tuple[str, int, int, int, int, int], ...] = (
    ("stage1_32x32_s1", 64, 64, 32, 32, 1),
    ("stage2_32x32_s2", 64, 128, 32, 32, 2),
    ("stage2_16x16_s1", 128, 128, 16, 16, 1),
    ("stage3_16x16_s2", 128, 256, 16, 16, 2),
    ("stage3_8x8_s1", 256, 256, 8, 8, 1),
    ("stage4_8x8_s2", 256, 512, 8, 8, 2),
    ("stage4_4x4_s1", 512, 512, 4, 4, 1),
    ("speech_stage1_64x64_s1", 64, 64, 64, 64, 1),
)

MICRO_VARIANTS: tuple[str, ...] = (
    "pytorch_fp32",
    "pytorch_fp16",
    "pytorch_qat",
    "triton_w1a1_total",
    "triton_w1a1_conv_only",
    "triton_bitpack_only",
)

E2E_VARIANTS: tuple[str, ...] = (
    "pytorch_fp32",
    "pytorch_fp16",
    "pytorch_qat_trained",
    "triton_w1a1_trained",
    "triton_w1a1_random_frozen_all",
    "triton_w1a1_random_train_bn",
)

DATASET_META: dict[str, dict[str, int]] = {
    "cifar100": {"in_channels": 3, "num_classes": 100, "height": 32, "width": 32},
    "speech_commands": {"in_channels": 1, "num_classes": 12, "height": 64, "width": 64},
}

MICRO_FIELDS: tuple[str, ...] = (
    "layer",
    "batch_size",
    "in_channels",
    "out_channels",
    "height",
    "width",
    "stride",
    "variant",
    "p50_ms",
    "p25_ms",
    "p75_ms",
    "mean_ms",
    "min_ms",
    "max_ms",
    "peak_vram_mb",
    "allocated_after_mb",
    "throughput_sps",
    "bitpack_share_pct",
    "speedup_vs_fp32",
    "speedup_vs_fp16",
    "speedup_vs_qat",
)

E2E_FIELDS: tuple[str, ...] = (
    "dataset",
    "batch_size",
    "variant",
    "test_top1",
    "train_reported_test_top1",
    "trainable_params",
    "model_memory_mb",
    "checkpoint_size_bytes",
    "checkpoint_size_mb",
    "fp16_state_dict_size_mb",
    "file_compression_ratio",
    "binary_conv_compression_ratio",
    "p50_ms",
    "p25_ms",
    "p75_ms",
    "mean_ms",
    "min_ms",
    "max_ms",
    "peak_vram_mb",
    "allocated_after_mb",
    "throughput_sps",
    "speedup_vs_fp32",
    "speedup_vs_fp16",
    "speedup_vs_qat",
)

MICRO_JSON_NAME = "microbench_layers.json"
MICRO_CSV_NAME = "microbench_layers.csv"
E2E_JSON_NAME = "e2e_benchmark_summary.json"
E2E_CSV_NAME = "e2e_benchmark_summary.csv"

MIN_WARMUP = 25
MIN_REPEATS = 10
VRAM_LEAK_TOLERANCE_BYTES = 1024**2
EVAL_BATCH_SIZE = 256
EVAL_NUM_WORKERS = 4


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_batch_sizes(raw: str) -> list[int]:
    """Parse a comma-separated list of positive batch sizes, preserving order."""
    sizes: list[int] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        try:
            value = int(cleaned)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"invalid batch size {cleaned!r}; expected a positive integer"
            ) from error
        if value <= 0:
            raise argparse.ArgumentTypeError(f"batch size must be positive, got {value}")
        if value not in sizes:
            sizes.append(value)
    if not sizes:
        raise argparse.ArgumentTypeError("at least one batch size must be specified")
    return sizes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile FP32/FP16/W1A1 CIFAR-ResNet-18 inference on a GPU: layer "
            "microbenchmarks and closed end-to-end accuracy/latency tables."
        )
    )
    parser.add_argument(
        "--suite",
        choices=SUITE_CHOICES,
        default="all",
        help="benchmark suite to run",
    )
    parser.add_argument(
        "--datasets",
        choices=DATASET_CHOICES,
        default="all",
        help="dataset(s) used by the end-to-end suite",
    )
    parser.add_argument(
        "--batch-sizes",
        type=parse_batch_sizes,
        default=parse_batch_sizes("1,8,32,128"),
        help="comma-separated batch sizes, e.g. '1,8,32,128'",
    )
    parser.add_argument("--warmup", type=int, default=25, help="warmup iterations per measurement")
    parser.add_argument("--repeats", type=int, default=100, help="timed iterations per measurement")
    parser.add_argument(
        "--allow-short-warmup",
        action="store_true",
        help=f"allow --warmup below {MIN_WARMUP} or --repeats below {MIN_REPEATS} (unit tests only)",
    )
    parser.add_argument("--seed", type=int, default=42, help="run seed used to locate checkpoints")
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="dataset directory used to re-evaluate FP32 test accuracy without TF32",
    )
    parser.add_argument(
        "--skip-fp32-reeval",
        action="store_true",
        help="reuse the accuracy recorded in metrics.json instead of re-running the FP32 test set",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="root directory with FP32 and QAT checkpoints",
    )
    parser.add_argument(
        "--packed-dir",
        default="./checkpoints/packed",
        help="directory with packed uint32/fp16 deployment checkpoints",
    )
    parser.add_argument("--run-dir", default="./runs", help="root run directory with metrics.json")
    parser.add_argument(
        "--artifacts-dir",
        default="./artifacts",
        help="directory with training/evaluation summaries and benchmark outputs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing benchmark JSON/CSV outputs",
    )
    return parser.parse_args(argv)


def validate_cli_settings(args: argparse.Namespace) -> None:
    """Reject measurement settings too short for stable real-GPU profiling."""
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("--warmup must be non-negative and --repeats must be positive")
    if args.allow_short_warmup:
        return
    if args.warmup < MIN_WARMUP:
        raise ValueError(
            f"--warmup must be at least {MIN_WARMUP} for real GPU profiling "
            "(pass --allow-short-warmup for synthetic runs)"
        )
    if args.repeats < MIN_REPEATS:
        raise ValueError(
            f"--repeats must be at least {MIN_REPEATS} for real GPU profiling "
            "(pass --allow-short-warmup for synthetic runs)"
        )


# ---------------------------------------------------------------------------
# Measurement primitives
# ---------------------------------------------------------------------------


def summarize_latency(samples_ms: Iterable[float]) -> dict[str, float]:
    """Compute percentile and moment statistics of per-run latency samples."""
    values = np.asarray(list(samples_ms), dtype=np.float64)
    if values.size == 0:
        raise ValueError("cannot summarize an empty latency sample")
    if not np.isfinite(values).all():
        raise ValueError("latency samples contain non-finite values")
    return {
        "p25_ms": float(np.percentile(values, 25)),
        "p50_ms": float(np.percentile(values, 50)),
        "p75_ms": float(np.percentile(values, 75)),
        "mean_ms": float(values.mean()),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


@contextmanager
def tf32_disabled() -> Any:
    """Temporarily disable TF32 for cuDNN convolutions and CUDA matmuls."""
    previous_cudnn = torch.backends.cudnn.allow_tf32
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous_cudnn
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul


def measure_cuda_fn(
    fn: Callable[[], Any],
    warmup: int = 25,
    repeats: int = 100,
) -> dict[str, float]:
    """Measure a CUDA callable with CUDA events and peak-memory tracking.

    Warmup absorbs Triton autotuning and cuDNN algorithm selection. Each timed
    run is bracketed by a ``torch.cuda.Event`` pair and synchronized, so the
    elapsed times reflect GPU work only. Peak VRAM is measured separately on a
    clean allocator: ``reset_peak_memory_stats`` is called after the model and
    inputs are resident, so the reported peak covers model + activations.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be positive, got {repeats}")
    if not torch.cuda.is_available():
        raise RuntimeError("measure_cuda_fn requires a CUDA device")

    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        samples: list[float] = []
        for _ in range(repeats):
            start_event.record()
            fn()
            end_event.record()
            torch.cuda.synchronize()
            samples.append(start_event.elapsed_time(end_event))

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        allocated_after_mb = torch.cuda.memory_allocated() / (1024**2)

    stats = summarize_latency(samples)
    stats["peak_vram_mb"] = float(peak_vram_mb)
    stats["allocated_after_mb"] = float(allocated_after_mb)
    return stats


def collect_environment() -> dict[str, Any]:
    """Collect GPU, CUDA, PyTorch, and Triton metadata for the result files."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU metadata requested but CUDA is not available")
    try:
        triton_version: str | None = metadata.version("triton")
    except metadata.PackageNotFoundError:
        triton_version = None
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "triton_version": triton_version,
        "tf32_disabled_for_fp32": True,
    }


def release_and_check_gpu_memory(baseline_bytes: int, context: str) -> None:
    """Drop freed tensors and verify VRAM returns to the pre-variant baseline."""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated()
    leaked = allocated - baseline_bytes
    if leaked > VRAM_LEAK_TOLERANCE_BYTES:
        raise RuntimeError(
            f"VRAM leak after {context}: {leaked / (1024**2):.2f} MiB above the "
            f"{baseline_bytes / (1024**2):.2f} MiB baseline "
            f"(tolerance {VRAM_LEAK_TOLERANCE_BYTES / (1024**2):.2f} MiB)"
        )


def tensor_bytes(module: nn.Module) -> int:
    """Return the resident byte size of all parameters and buffers of a module."""
    tensors = list(module.parameters()) + list(module.buffers())
    return int(sum(tensor.numel() * tensor.element_size() for tensor in tensors))


def trainable_parameters(module: nn.Module) -> int:
    """Count parameters that still receive gradients."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Suite A: layer microbenchmarks
# ---------------------------------------------------------------------------


def _micro_tf32_policy(variant: str) -> bool:
    """Return True when the variant must run with TF32 disabled."""
    return variant in ("pytorch_fp32", "pytorch_qat")


def _build_triton_layer_state(
    layer: tuple[str, int, int, int, int, int],
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic packed weights, epilogue factors, and FP16 activations."""
    _name, c_in, c_out, height, width, _stride = layer
    shape = (batch_size, c_in, height, width)
    x_fp16 = torch.randn(shape, device=device, dtype=torch.float16)

    generator = torch.Generator().manual_seed(1234 + c_in * 100 + c_out)
    reference_weight = torch.randn(c_out, c_in, 3, 3, generator=generator)
    w_packed = pack_binary_weights(reference_weight >= 0).to(device)
    # Column-major backing with stride(0) == 1 lets the kernel load weights coalesced.
    w_packed_t = w_packed.t().contiguous().t()

    alpha = reference_weight.abs().mean(dim=(1, 2, 3)).to(device)
    eff_scale = (alpha * torch.ones(c_out, device=device)).contiguous()
    eff_bias = torch.zeros(c_out, device=device)
    beta = torch.zeros(c_in, device=device, dtype=torch.float16)
    return x_fp16, w_packed_t, eff_scale, eff_bias, beta


def build_microbench_closure(
    variant: str,
    layer: tuple[str, int, int, int, int, int],
    batch_size: int,
    device: torch.device,
) -> Callable[[], Any]:
    """Build a single measurement closure so each variant owns its VRAM footprint."""
    _name, c_in, c_out, height, width, stride = layer
    shape = (batch_size, c_in, height, width)

    if variant == "pytorch_fp32":
        x_fp32 = torch.randn(shape, device=device, dtype=torch.float32)
        conv = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False).to(device).eval()
        bn = nn.BatchNorm2d(c_out).to(device).eval()
        return lambda: bn(conv(x_fp32))

    if variant == "pytorch_fp16":
        x_fp16 = torch.randn(shape, device=device, dtype=torch.float16)
        conv = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False).to(device).half().eval()
        bn = nn.BatchNorm2d(c_out).to(device).half().eval()
        return lambda: bn(conv(x_fp16))

    if variant == "pytorch_qat":
        x_fp32 = torch.randn(shape, device=device, dtype=torch.float32)
        binary_conv = BinaryConv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1)
        binary_conv = binary_conv.to(device).eval()
        bn = nn.BatchNorm2d(c_out).to(device).eval()
        return lambda: bn(binary_conv(x_fp32))

    if variant not in ("triton_w1a1_total", "triton_w1a1_conv_only", "triton_bitpack_only"):
        raise ValueError(f"unknown microbenchmark variant {variant!r}")

    x_fp16, w_packed_t, eff_scale, eff_bias, beta = _build_triton_layer_state(
        layer, batch_size, device
    )
    if variant == "triton_bitpack_only":
        return lambda: pack_activations_triton(x_fp16, beta)

    if variant == "triton_w1a1_conv_only":
        x_packed = pack_activations_triton(x_fp16, beta)
        return lambda: bin_conv_implicit_gemm(
            x_packed,
            w_packed_t,
            stride=stride,
            padding=1,
            eff_scale=eff_scale,
            eff_bias=eff_bias,
            out_dtype=torch.float16,
        )

    def _triton_total() -> torch.Tensor:
        packed = pack_activations_triton(x_fp16, beta)
        return bin_conv_implicit_gemm(
            packed,
            w_packed_t,
            stride=stride,
            padding=1,
            eff_scale=eff_scale,
            eff_bias=eff_bias,
            out_dtype=torch.float16,
        )

    return _triton_total


def run_layer_microbenchmarks(
    batch_sizes: Sequence[int],
    warmup: int,
    repeats: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Measure all layer shapes and variants for Suite A."""
    rows: list[dict[str, Any]] = []
    for layer in MICRO_LAYER_SHAPES:
        name, c_in, c_out, height, width, stride = layer
        for batch_size in batch_sizes:
            stats: dict[str, dict[str, float]] = {}
            for variant in MICRO_VARIANTS:
                baseline_bytes = torch.cuda.memory_allocated()
                closure = build_microbench_closure(variant, layer, batch_size, device)
                context = tf32_disabled() if _micro_tf32_policy(variant) else nullcontext()
                with context:
                    stats[variant] = measure_cuda_fn(
                        closure,
                        warmup=warmup,
                        repeats=repeats,
                    )
                del closure
                release_and_check_gpu_memory(
                    baseline_bytes,
                    f"microbenchmark {name} B={batch_size} {variant}",
                )

            total_p50 = stats["triton_w1a1_total"]["p50_ms"]
            bitpack_p50 = stats["triton_bitpack_only"]["p50_ms"]
            bitpack_share = 100.0 * bitpack_p50 / total_p50 if total_p50 > 0 else None
            reference = {
                "speedup_vs_fp32": stats["pytorch_fp32"]["p50_ms"],
                "speedup_vs_fp16": stats["pytorch_fp16"]["p50_ms"],
                "speedup_vs_qat": stats["pytorch_qat"]["p50_ms"],
            }

            for variant in MICRO_VARIANTS:
                variant_stats = stats[variant]
                p50 = variant_stats["p50_ms"]
                row: dict[str, Any] = {
                    "layer": name,
                    "batch_size": batch_size,
                    "in_channels": c_in,
                    "out_channels": c_out,
                    "height": height,
                    "width": width,
                    "stride": stride,
                    "variant": variant,
                    **variant_stats,
                    "throughput_sps": batch_size * 1000.0 / p50 if p50 > 0 else None,
                    "bitpack_share_pct": (
                        bitpack_share
                        if variant in ("triton_w1a1_total", "triton_w1a1_conv_only")
                        else None
                    ),
                }
                for metric, reference_p50 in reference.items():
                    row[metric] = reference_p50 / p50 if p50 > 0 else None
                rows.append(row)
            bitpack_label = f"{bitpack_share:.1f}%" if bitpack_share is not None else "n/a"
            print(
                f"micro {name:<24} B={batch_size:<4} "
                f"fp32={stats['pytorch_fp32']['p50_ms']:.3f}ms "
                f"fp16={stats['pytorch_fp16']['p50_ms']:.3f}ms "
                f"qat={stats['pytorch_qat']['p50_ms']:.3f}ms "
                f"triton={total_p50:.3f}ms (bitpack {bitpack_label})"
            )
    return rows


# ---------------------------------------------------------------------------
# Suite B: end-to-end trained models
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_packed_path(
    packed_dir: Path,
    mode: str,
    dataset: str,
    seed: int,
    entry: dict[str, Any] | None = None,
) -> Path:
    """Resolve the packed checkpoint, preferring the path recorded in the summary."""
    if entry is not None:
        for key in ("output_path", "packed_checkpoint_path", "packed_path"):
            value = entry.get(key)
            if value:
                recorded = Path(value)
                if recorded.is_file():
                    return recorded
    candidates = (
        packed_dir / f"packed_bin_{mode}_{dataset}_seed{seed}.pt",
        packed_dir / f"bin_{mode}_{dataset}_seed{seed}_packed.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = "\n  - ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"packed checkpoint not found; tried:\n  - {tried}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary_seed(summary: dict[str, Any]) -> int | None:
    value = summary.get("seed")
    if value is not None:
        return int(value)
    nested = summary.get("metadata")
    if isinstance(nested, dict) and nested.get("seed") is not None:
        return int(nested["seed"])
    return None


def validate_summary_seed(
    summary: dict[str, Any],
    label: str,
    expected_seed: int,
) -> None:
    """Reject a summary that does not belong to the requested seed."""
    seed = _summary_seed(summary)
    if seed is None:
        raise ValueError(
            f"{label} has no seed field; cannot verify that it matches --seed {expected_seed}"
        )
    if seed != expected_seed:
        raise ValueError(f"{label} was produced with seed {seed}, expected --seed {expected_seed}")


def _entry_seed(entry: dict[str, Any]) -> int | None:
    for key in ("eval_seed", "checkpoint_seed", "seed"):
        value = entry.get(key)
        if value is not None:
            return int(value)
    return None


def _metrics_seed(metrics: dict[str, Any]) -> int | None:
    config = metrics.get("config")
    if isinstance(config, dict) and config.get("seed") is not None:
        return int(config["seed"])
    nested = metrics.get("metadata")
    if isinstance(nested, dict) and nested.get("seed") is not None:
        return int(nested["seed"])
    return None


def _triton_summary_results(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize the structured ``results`` map of triton_eval_summary.json."""
    results = summary.get("results")
    if isinstance(results, dict) and results:
        return results
    rebuilt: dict[str, dict[str, Any]] = {}
    for entry in summary.get("entries", []) or []:
        if not isinstance(entry, dict):
            continue
        dataset = entry.get("dataset") or "unknown"
        mode = entry.get("mode") or "unknown"
        rebuilt.setdefault(str(dataset), {})[str(mode)] = entry
    return rebuilt


def _triton_entry(
    triton_results: dict[str, dict[str, Any]],
    dataset: str,
    mode: str,
) -> dict[str, Any]:
    entry = triton_results.get(dataset, {}).get(mode)
    if not isinstance(entry, dict):
        raise KeyError(
            f"triton_eval_summary.json has no entry for dataset={dataset!r}, mode={mode!r}"
        )
    return entry


def _size_stats(entry: dict[str, Any]) -> dict[str, Any]:
    stats = entry.get("size_stats")
    return stats if isinstance(stats, dict) else {}


def _required_inputs(datasets: Sequence[str], args: argparse.Namespace) -> list[Path]:
    """List base inputs; packed checkpoints are validated from summary entry paths."""
    checkpoint_dir = Path(args.checkpoint_dir)
    run_dir = Path(args.run_dir)
    artifacts_dir = Path(args.artifacts_dir)

    required: list[Path] = [
        artifacts_dir / "training_matrix_summary.json",
        artifacts_dir / "triton_eval_summary.json",
    ]
    for dataset in datasets:
        required.extend(
            [
                run_dir / f"fp_{dataset}_seed{args.seed}" / "metrics.json",
                checkpoint_dir / f"fp_{dataset}_seed{args.seed}" / "best.pt",
                checkpoint_dir / f"bin_trained_{dataset}_seed{args.seed}" / "best.pt",
            ]
        )
    return required


def _validate_triton_entry(
    entry: dict[str, Any],
    dataset: str,
    mode: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Validate one export record and return its authoritative paths and accuracies."""
    if entry.get("dataset") not in (None, dataset):
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} reports dataset={entry['dataset']!r}"
        )
    if entry.get("mode") not in (None, mode):
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} reports mode={entry['mode']!r}"
        )
    eval_seed = entry.get("eval_seed")
    if eval_seed is None:
        # Older exports stored only one seed; treat it as the evaluation seed.
        eval_seed = entry.get("seed")
    if eval_seed is None:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} has no eval_seed; "
            "re-run export_binary.py with the current checkpoint"
        )
    if int(eval_seed) != seed:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} has eval_seed={eval_seed}, "
            f"which does not match --seed {seed}"
        )
    for seed_field in ("checkpoint_seed", "seed"):
        recorded = entry.get(seed_field)
        if recorded is not None and int(recorded) != seed:
            raise ValueError(
                f"triton_eval_summary.json entry {dataset}/{mode} has {seed_field}={recorded}, "
                f"which does not match --seed {seed}"
            )

    eval_metrics = entry.get("eval")
    if not isinstance(eval_metrics, dict) or not eval_metrics:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} has no evaluation results; "
            "re-run export_binary.py without --skip-eval"
        )
    qat_top1 = (eval_metrics.get("qat_fp32") or {}).get("top1")
    triton_top1 = (eval_metrics.get("triton_w1a1") or {}).get("top1")
    if qat_top1 is None or triton_top1 is None:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} is missing qat_fp32.top1 or "
            "triton_w1a1.top1; re-run export_binary.py without --skip-eval"
        )

    packed_path = resolve_packed_path(
        Path(args.packed_dir),
        mode,
        dataset,
        seed,
        entry=entry,
    )

    source_sha = entry.get("source_checkpoint_sha256")
    if not source_sha:
        raise ValueError(
            f"triton_eval_summary.json entry {dataset}/{mode} has no source_checkpoint_sha256; "
            "the packed checkpoint provenance cannot be verified"
        )
    canonical_qat_path = (
        Path(args.checkpoint_dir) / f"bin_{mode}_{dataset}_seed{seed}" / "best.pt"
    )
    qat_path_value = entry.get("qat_checkpoint_path")
    qat_path = Path(qat_path_value) if qat_path_value else canonical_qat_path
    if not qat_path.is_file():
        if canonical_qat_path.is_file():
            qat_path = canonical_qat_path
        else:
            raise FileNotFoundError(
                f"QAT checkpoint for {dataset}/{mode} not found: {qat_path}"
            )
    actual_source_sha = _sha256_file(qat_path)
    if actual_source_sha != str(source_sha):
        raise ValueError(
            f"packed checkpoint for {dataset}/{mode} is stale: {qat_path} has sha256 "
            f"{actual_source_sha[:12]}..., but triton_eval_summary.json recorded "
            f"{str(source_sha)[:12]}...; re-run export_binary.py"
        )

    packed_sha_checked = False
    for key in ("packed_checkpoint_sha256", "packed_sha256"):
        if key not in entry:
            continue
        expected_packed_sha = entry.get(key)
        if not isinstance(expected_packed_sha, str) or not expected_packed_sha:
            raise ValueError(
                f"triton_eval_summary.json entry {dataset}/{mode} has an empty {key}"
            )
        if not packed_sha_checked:
            actual_packed_sha = _sha256_file(packed_path)
            packed_sha_checked = True
        if actual_packed_sha != expected_packed_sha:
            raise ValueError(
                f"packed checkpoint {packed_path} does not match {key} recorded in "
                "triton_eval_summary.json"
            )

    return {
        "entry": entry,
        "packed_path": packed_path,
        "qat_checkpoint_path": qat_path,
        "qat_top1": float(qat_top1),
        "triton_top1": float(triton_top1),
    }


def build_e2e_context(
    datasets: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Validate every end-to-end input up front and return per-dataset benchmark context."""
    artifacts_dir = Path(args.artifacts_dir)
    run_dir = Path(args.run_dir)
    seed = args.seed

    matrix_summary = _load_json(artifacts_dir / "training_matrix_summary.json")
    validate_summary_seed(matrix_summary, "training_matrix_summary.json", seed)
    matrix_results = matrix_summary.get("results") or {}
    if not isinstance(matrix_results, dict):
        raise TypeError("training_matrix_summary.json has no 'results' mapping")

    triton_summary = _load_json(artifacts_dir / "triton_eval_summary.json")
    validate_summary_seed(triton_summary, "triton_eval_summary.json", seed)
    if triton_summary.get("skip_eval") is True:
        raise ValueError(
            "triton_eval_summary.json was produced with --skip-eval and has no measured accuracies"
        )
    triton_results = _triton_summary_results(triton_summary)

    contexts: dict[str, dict[str, Any]] = {}
    for dataset in datasets:
        metrics_path = run_dir / f"fp_{dataset}_seed{seed}" / "metrics.json"
        fp_metrics = _load_json(metrics_path)
        if not isinstance(fp_metrics, dict):
            raise TypeError(f"{metrics_path} must contain a JSON object")
        metrics_seed = _metrics_seed(fp_metrics)
        if metrics_seed is None:
            raise ValueError(f"{metrics_path} has no seed field for verification")
        if metrics_seed != seed:
            raise ValueError(
                f"{metrics_path} was produced with seed {metrics_seed}, expected --seed {seed}"
            )
        fp_top1 = (fp_metrics.get("test_fp32") or {}).get("top1")
        if fp_top1 is None:
            raise ValueError(f"{metrics_path} has no test_fp32.top1")
        fp16_top1 = (fp_metrics.get("test_fp16") or {}).get("top1")
        if fp16_top1 is None:
            raise ValueError(
                f"{metrics_path} has no test_fp16.top1; train the FP32 baseline on CUDA "
                "with eval_fp16 enabled"
            )

        matrix_entry = (matrix_results.get(dataset) or {}).get("trained")
        reported_qat_top1 = (
            matrix_entry.get("test_top1") if isinstance(matrix_entry, dict) else None
        )
        if reported_qat_top1 is None:
            raise ValueError(
                f"training_matrix_summary.json has no trained accuracy for {dataset!r}"
            )

        triton_entries: dict[str, dict[str, Any]] = {}
        for mode in ("trained", "random_frozen_all", "random_train_bn"):
            entry = _triton_entry(triton_results, dataset, mode)
            triton_entries[mode] = _validate_triton_entry(entry, dataset, mode, seed, args)

        contexts[dataset] = {
            "fp_metrics": fp_metrics,
            "fp_metrics_path": metrics_path,
            "fp_top1": float(fp_top1),
            "fp16_top1": float(fp16_top1),
            "qat_reported_top1": float(reported_qat_top1),
            "qat_eval_top1": triton_entries["trained"]["qat_top1"],
            "qat_checkpoint_path": triton_entries["trained"]["qat_checkpoint_path"],
            "triton": triton_entries,
            "fp32_reeval_top1": None,
            "fp16_reeval_top1": None,
            "fp16_checkpoint_size_bytes": 0,
            "fp16_state_dict_size_mb": 0.0,
        }
    return contexts


def preflight_check(
    datasets: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Fail before any benchmarking on missing files or inconsistent artifacts."""
    missing = [path for path in _required_inputs(datasets, args) if not path.is_file()]
    if missing:
        listed = "\n  - ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "required benchmark inputs are missing (train/evaluate/export the models first):\n"
            f"  - {listed}"
        )
    validate_fp16_outputs(datasets, args)
    return build_e2e_context(datasets, args)


def _output_paths(args: argparse.Namespace, suite: str) -> list[Path]:
    artifacts_dir = Path(args.artifacts_dir)
    paths: list[Path] = []
    if suite in ("all", "micro"):
        paths.extend([artifacts_dir / MICRO_JSON_NAME, artifacts_dir / MICRO_CSV_NAME])
    if suite in ("all", "e2e"):
        paths.extend([artifacts_dir / E2E_JSON_NAME, artifacts_dir / E2E_CSV_NAME])
    return paths


def validate_outputs(args: argparse.Namespace) -> None:
    """Refuse to clobber existing benchmark outputs unless ``--overwrite`` is set."""
    if args.overwrite:
        return
    existing = [str(path) for path in _output_paths(args, args.suite) if path.exists()]
    if existing:
        raise FileExistsError(
            "benchmark output(s) already exist (pass --overwrite to replace): "
            + ", ".join(existing)
        )


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


def rows_to_csv(rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> str:
    """Serialize rows to CSV text with empty cells for missing optional values."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: _csv_value(row.get(field)) for field in fieldnames})
    return buffer.getvalue()


def _write_temp_text(directory: Path, filename: str, text: str) -> Path:
    """Write ``text`` to a unique temporary file next to the final output."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=directory,
        prefix=f".{filename}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    temp_path.write_text(text, encoding="utf-8")
    return temp_path


def _backup_file(path: Path) -> Path:
    """Copy ``path`` to a unique sibling backup file and return the backup path."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".bak",
        delete=False,
    ) as handle:
        backup_path = Path(handle.name)
    shutil.copy2(path, backup_path)
    return backup_path


def write_results(
    json_path: Path,
    csv_path: Path,
    payload: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    """Publish the JSON and CSV files jointly after both temp files are written.

    Nothing is published until both serializations succeed. With
    ``overwrite=False`` the pair is linked into place and a failed second link
    rolls back the first, so a concurrent writer can never leave a lone JSON.
    """
    if not overwrite:
        existing = [str(path) for path in (json_path, csv_path) if path.exists()]
        if existing:
            raise FileExistsError(
                "benchmark output(s) already exist (pass --overwrite to replace): "
                + ", ".join(existing)
            )

    json_text = json.dumps(payload, indent=2)
    csv_text = rows_to_csv(rows, fieldnames)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    temp_json: Path | None = None
    temp_csv: Path | None = None
    backup_json: Path | None = None
    published: list[Path] = []
    try:
        temp_json = _write_temp_text(json_path.parent, json_path.name, json_text)
        temp_csv = _write_temp_text(csv_path.parent, csv_path.name, csv_text)

        if overwrite:
            if json_path.exists():
                backup_json = _backup_file(json_path)
            try:
                os.replace(temp_json, json_path)
                temp_json = None
                published.append(json_path)
                os.replace(temp_csv, csv_path)
                temp_csv = None
                published.append(csv_path)
            except BaseException:
                if backup_json is not None:
                    os.replace(backup_json, json_path)
                    backup_json = None
                elif json_path.exists():
                    json_path.unlink(missing_ok=True)
                raise
            if backup_json is not None:
                backup_json.unlink(missing_ok=True)
                backup_json = None
        else:
            os.link(temp_json, json_path)
            published.append(json_path)
            os.link(temp_csv, csv_path)
            published.append(csv_path)
            temp_json.unlink()
            temp_json = None
            temp_csv.unlink()
            temp_csv = None
    except BaseException:
        if not overwrite:
            for path in published:
                path.unlink(missing_ok=True)
        raise
    finally:
        if temp_json is not None:
            temp_json.unlink(missing_ok=True)
        if temp_csv is not None:
            temp_csv.unlink(missing_ok=True)


def _load_fp_model(
    checkpoint_path: Path,
    in_channels: int,
    num_classes: int,
    device: torch.device,
) -> CIFARResNet18:
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
    model = CIFARResNet18(in_channels=in_channels, num_classes=num_classes)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def _load_qat_model(
    checkpoint_path: Path,
    meta: dict[str, int],
    device: torch.device,
) -> BinaryCIFARResNet18:
    model, _ = load_qat_model_from_checkpoint(checkpoint_path, map_location="cpu")
    if model.in_channels != meta["in_channels"] or model.num_classes != meta["num_classes"]:
        raise ValueError(
            f"{checkpoint_path} has in_channels={model.in_channels}, "
            f"num_classes={model.num_classes}; expected "
            f"{meta['in_channels']} and {meta['num_classes']}"
        )
    return model.to(device).eval()


def _build_test_loader(dataset: str, args: argparse.Namespace) -> Any:
    """Build the official test loader used to re-check FP32 accuracy without TF32."""
    if dataset == "cifar100":
        from itmo_quant.data import get_cifar100_dataloaders

        _, _, test_loader = get_cifar100_dataloaders(
            args.data_dir,
            eval_batch_size=EVAL_BATCH_SIZE,
            num_workers=EVAL_NUM_WORKERS,
            seed=args.seed,
        )
        return test_loader

    from itmo_quant.data import get_speech_commands_dataloaders

    _, _, test_loader = get_speech_commands_dataloaders(
        args.data_dir,
        eval_batch_size=EVAL_BATCH_SIZE,
        num_workers=EVAL_NUM_WORKERS,
        seed=args.seed,
    )
    return test_loader


def _save_fp16_checkpoint(model: nn.Module, path: Path, *, overwrite: bool) -> Path:
    """Save a real half-precision state_dict file so its on-disk size is measured."""
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"FP16 checkpoint already exists: {path} (pass --overwrite to replace)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    try:
        state_dict = {
            name: tensor.detach().to("cpu", copy=True)
            for name, tensor in model.state_dict().items()
        }
        torch.save(state_dict, temp_path)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def _fp16_checkpoint_path(dataset: str, args: argparse.Namespace) -> Path:
    return Path(args.packed_dir) / f"fp16_{dataset}_seed{args.seed}.pt"


def validate_fp16_outputs(datasets: Sequence[str], args: argparse.Namespace) -> None:
    """Refuse to replace existing FP16 checkpoint files unless ``--overwrite`` is set."""
    if args.overwrite:
        return
    existing = [str(_fp16_checkpoint_path(dataset, args)) for dataset in datasets]
    conflicts = [path for path in existing if Path(path).exists()]
    if conflicts:
        raise FileExistsError(
            "FP16 checkpoint output(s) already exist (pass --overwrite to replace): "
            + ", ".join(conflicts)
        )


def prepare_fp16_checkpoint(
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Export the FP16 deployment file once per dataset and measure its real size."""
    meta = DATASET_META[dataset]
    path = _fp16_checkpoint_path(dataset, args)
    baseline_bytes = torch.cuda.memory_allocated()
    model = _load_fp_model(
        Path(args.checkpoint_dir) / f"fp_{dataset}_seed{args.seed}" / "best.pt",
        meta["in_channels"],
        meta["num_classes"],
        device,
    ).half().eval()
    try:
        saved_path = _save_fp16_checkpoint(model, path, overwrite=args.overwrite)
        result = {
            "checkpoint_size_bytes": int(saved_path.stat().st_size),
            "state_dict_size_mb": tensor_bytes(model) / (1024**2),
        }
    finally:
        del model
        release_and_check_gpu_memory(baseline_bytes, f"FP16 checkpoint export on {dataset}")
    print(f"e2e {dataset:<16} FP16 checkpoint written to {saved_path}")
    return result


def reevaluate_test_top1(
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Re-measure FP32 (no TF32) and true FP16 test accuracy on the benchmarked weights."""
    meta = DATASET_META[dataset]
    path = Path(args.checkpoint_dir) / f"fp_{dataset}_seed{args.seed}" / "best.pt"
    baseline_bytes = torch.cuda.memory_allocated()
    model = _load_fp_model(path, meta["in_channels"], meta["num_classes"], device)
    try:
        test_loader = _build_test_loader(dataset, args)
        with tf32_disabled():
            fp32_metrics = evaluate_model(model, test_loader, device, fp16=False)
        fp16_metrics = evaluate_model(model, test_loader, device, fp16=True)
        result = {
            "fp32": float(fp32_metrics["top1"]),
            "fp16": float(fp16_metrics["top1"]),
        }
    finally:
        del model
        release_and_check_gpu_memory(baseline_bytes, f"test re-evaluation on {dataset}")
    print(
        f"e2e {dataset:<16} re-evaluated Top-1: FP32 (no TF32) {result['fp32']:.2f}%, "
        f"FP16 {result['fp16']:.2f}%"
    )
    return result


def _prepare_e2e_variant(
    variant: str,
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Load one deployment variant and return its measured metadata."""
    meta = DATASET_META[dataset]
    checkpoint_dir = Path(args.checkpoint_dir)
    seed = args.seed
    in_channels = meta["in_channels"]

    if variant == "pytorch_fp32":
        path = checkpoint_dir / f"fp_{dataset}_seed{seed}" / "best.pt"
        model = _load_fp_model(path, in_channels, meta["num_classes"], device)
        test_top1 = context["fp32_reeval_top1"]
        if test_top1 is None:
            test_top1 = context["fp_top1"]
        return {
            "model": model,
            "input_dtype": torch.float32,
            "disable_tf32": True,
            "test_top1": float(test_top1),
            "train_reported_test_top1": float(context["fp_top1"]),
            "checkpoint_size_bytes": int(path.stat().st_size),
            "fp16_state_dict_size_mb": None,
            "file_compression_ratio": None,
            "binary_conv_compression_ratio": None,
        }

    if variant == "pytorch_fp16":
        path = checkpoint_dir / f"fp_{dataset}_seed{seed}" / "best.pt"
        model = _load_fp_model(path, in_channels, meta["num_classes"], device).half().eval()
        fp16_top1 = context["fp16_reeval_top1"]
        if fp16_top1 is None:
            fp16_top1 = context["fp16_top1"]
        return {
            "model": model,
            "input_dtype": torch.float16,
            "disable_tf32": False,
            "test_top1": float(fp16_top1),
            "train_reported_test_top1": float(context["fp16_top1"]),
            "checkpoint_size_bytes": int(context["fp16_checkpoint_size_bytes"]),
            "fp16_state_dict_size_mb": float(context["fp16_state_dict_size_mb"]),
            "file_compression_ratio": None,
            "binary_conv_compression_ratio": None,
        }

    if variant == "pytorch_qat_trained":
        path = context["qat_checkpoint_path"]
        model = _load_qat_model(path, meta, device)
        return {
            "model": model,
            "input_dtype": torch.float32,
            "disable_tf32": True,
            "test_top1": float(context["qat_eval_top1"]),
            "train_reported_test_top1": float(context["qat_reported_top1"]),
            "checkpoint_size_bytes": int(path.stat().st_size),
            "fp16_state_dict_size_mb": None,
            "file_compression_ratio": None,
            "binary_conv_compression_ratio": None,
        }

    mode_by_variant = {
        "triton_w1a1_trained": "trained",
        "triton_w1a1_random_frozen_all": "random_frozen_all",
        "triton_w1a1_random_train_bn": "random_train_bn",
    }
    mode = mode_by_variant[variant]
    entry_info = context["triton"][mode]
    entry = entry_info["entry"]
    path = entry_info["packed_path"]
    stats = _size_stats(entry)
    model = TritonBinaryResNet18.from_packed_checkpoint(path, device=device)
    return {
        "model": model,
        "input_dtype": torch.float16,
        "disable_tf32": False,
        "test_top1": float(entry_info["triton_top1"]),
        "train_reported_test_top1": None,
        "checkpoint_size_bytes": int(path.stat().st_size),
        "fp16_state_dict_size_mb": None,
        "file_compression_ratio": stats.get("file_compression_ratio"),
        "binary_conv_compression_ratio": stats.get("binary_conv_compression_ratio"),
    }


def _warmup_cuda_libraries(device: torch.device) -> None:
    """Initialize persistent cuBLAS/cuDNN workspaces once before baseline VRAM checks."""
    with torch.inference_mode():
        for dtype in (torch.float32, torch.float16):
            a = torch.zeros((16, 16), device=device, dtype=dtype)
            _ = a @ a
            conv = nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=False).to(
                device=device, dtype=dtype
            )
            x = torch.zeros((1, 4, 8, 8), device=device, dtype=dtype)
            _ = conv(x)
            del a, conv, x
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def run_e2e_benchmarks(
    datasets: Sequence[str],
    batch_sizes: Sequence[int],
    warmup: int,
    repeats: int,
    args: argparse.Namespace,
    device: torch.device,
    contexts: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Benchmark trained deployment models and join results with measured accuracy."""
    _warmup_cuda_libraries(device)
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        meta = DATASET_META[dataset]
        context = contexts[dataset]
        input_shape = (meta["in_channels"], meta["height"], meta["width"])
        print(f"\ne2e {dataset}: {meta['num_classes']} classes, input {input_shape}")
        if not args.skip_fp32_reeval:
            reevaluated = reevaluate_test_top1(dataset, args, device)
            context["fp32_reeval_top1"] = reevaluated["fp32"]
            context["fp16_reeval_top1"] = reevaluated["fp16"]
        fp16_info = prepare_fp16_checkpoint(dataset, args, device)
        context["fp16_checkpoint_size_bytes"] = fp16_info["checkpoint_size_bytes"]
        context["fp16_state_dict_size_mb"] = fp16_info["state_dict_size_mb"]

        for batch_size in batch_sizes:
            prepared: dict[str, dict[str, Any]] = {}
            stats: dict[str, dict[str, float]] = {}
            try:
                for variant in E2E_VARIANTS:
                    baseline_bytes = torch.cuda.memory_allocated()
                    info = _prepare_e2e_variant(variant, dataset, args, device, context)
                    model = info["model"]
                    info["trainable_params"] = trainable_parameters(model)
                    info["model_memory_mb"] = tensor_bytes(model) / (1024**2)
                    x = torch.randn(
                        (batch_size, *input_shape),
                        device=device,
                        dtype=info["input_dtype"],
                    )
                    tf32_context = tf32_disabled() if info["disable_tf32"] else nullcontext()
                    with tf32_context:
                        stats[variant] = measure_cuda_fn(
                            lambda model=model, x=x: model(x),
                            warmup=warmup,
                            repeats=repeats,
                        )
                    prepared[variant] = info
                    del x
                    del model
                    prepared[variant]["model"] = None
                    release_and_check_gpu_memory(
                        baseline_bytes,
                        f"e2e {dataset} B={batch_size} {variant}",
                    )

                reference = {
                    "speedup_vs_fp32": stats["pytorch_fp32"]["p50_ms"],
                    "speedup_vs_fp16": stats["pytorch_fp16"]["p50_ms"],
                    "speedup_vs_qat": stats["pytorch_qat_trained"]["p50_ms"],
                }
                for variant in E2E_VARIANTS:
                    info = prepared[variant]
                    variant_stats = stats[variant]
                    p50 = variant_stats["p50_ms"]
                    row: dict[str, Any] = {
                        "dataset": dataset,
                        "batch_size": batch_size,
                        "variant": variant,
                        "test_top1": info["test_top1"],
                        "train_reported_test_top1": info["train_reported_test_top1"],
                        "trainable_params": info["trainable_params"],
                        "model_memory_mb": info["model_memory_mb"],
                        "checkpoint_size_bytes": info["checkpoint_size_bytes"],
                        "checkpoint_size_mb": info["checkpoint_size_bytes"] / (1024**2),
                        "fp16_state_dict_size_mb": info["fp16_state_dict_size_mb"],
                        "file_compression_ratio": info["file_compression_ratio"],
                        "binary_conv_compression_ratio": info["binary_conv_compression_ratio"],
                        **variant_stats,
                        "throughput_sps": batch_size * 1000.0 / p50 if p50 > 0 else None,
                    }
                    for metric, reference_p50 in reference.items():
                        row[metric] = reference_p50 / p50 if p50 > 0 else None
                    rows.append(row)
            finally:
                for info in prepared.values():
                    info["model"] = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            print(
                f"e2e {dataset:<16} B={batch_size:<4} "
                f"fp32={stats['pytorch_fp32']['p50_ms']:.3f}ms "
                f"fp16={stats['pytorch_fp16']['p50_ms']:.3f}ms "
                f"qat={stats['pytorch_qat_trained']['p50_ms']:.3f}ms "
                f"triton={stats['triton_w1a1_trained']['p50_ms']:.3f}ms"
            )
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def print_microbench_table(rows: Sequence[dict[str, Any]]) -> None:
    header = (
        f"{'layer':<24}{'B':>5}{'variant':<24}{'p50 ms':>10}{'samples/s':>12}"
        f"{'peak MB':>9}{'vs FP32':>9}{'vs FP16':>9}{'vs QAT':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['layer']:<24}{row['batch_size']:>5}{row['variant']:<24}"
            f"{row['p50_ms']:>10.3f}{row['throughput_sps']:>12.1f}"
            f"{row['peak_vram_mb']:>9.1f}{row['speedup_vs_fp32']:>8.2f}x"
            f"{row['speedup_vs_fp16']:>8.2f}x{row['speedup_vs_qat']:>7.2f}x"
        )


def print_e2e_table(rows: Sequence[dict[str, Any]]) -> None:
    header = (
        f"{'dataset':<17}{'B':>5}{'variant':<32}{'Top-1':>8}{'p50 ms':>9}"
        f"{'samples/s':>11}{'peak MB':>9}{'model MB':>10}{'ckpt MB':>9}"
        f"{'vs FP32':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['dataset']:<17}{row['batch_size']:>5}{row['variant']:<32}"
            f"{row['test_top1']:>7.2f}%{row['p50_ms']:>9.3f}"
            f"{row['throughput_sps']:>11.1f}{row['peak_vram_mb']:>9.1f}"
            f"{row['model_memory_mb']:>10.2f}{row['checkpoint_size_mb']:>9.3f}"
            f"{row['speedup_vs_fp32']:>8.2f}x"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _run_micro_suite(args: argparse.Namespace, device: torch.device) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    rows = run_layer_microbenchmarks(args.batch_sizes, args.warmup, args.repeats, device)
    payload = {
        "seed": args.seed,
        "metadata": {
            **collect_environment(),
            "suite": "microbench_layers",
            "seed": args.seed,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "layers": [
            {
                "name": name,
                "in_channels": c_in,
                "out_channels": c_out,
                "height": height,
                "width": width,
                "stride": stride,
            }
            for name, c_in, c_out, height, width, stride in MICRO_LAYER_SHAPES
        ],
        "batch_sizes": list(args.batch_sizes),
        "rows": rows,
    }
    write_results(
        artifacts_dir / MICRO_JSON_NAME,
        artifacts_dir / MICRO_CSV_NAME,
        payload,
        rows,
        MICRO_FIELDS,
        overwrite=args.overwrite,
    )
    print_microbench_table(rows)
    print(f"\nLayer microbenchmarks written to {artifacts_dir / MICRO_JSON_NAME}")


def _run_e2e_suite(
    args: argparse.Namespace,
    device: torch.device,
    datasets: Sequence[str],
    contexts: dict[str, dict[str, Any]],
) -> None:
    artifacts_dir = Path(args.artifacts_dir)
    rows = run_e2e_benchmarks(
        datasets,
        args.batch_sizes,
        args.warmup,
        args.repeats,
        args,
        device,
        contexts,
    )
    payload = {
        "seed": args.seed,
        "metadata": {
            **collect_environment(),
            "suite": "e2e_benchmark",
            "seed": args.seed,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "checkpoint_dir": str(args.checkpoint_dir),
            "packed_dir": str(args.packed_dir),
            "run_dir": str(args.run_dir),
            "skip_fp32_reeval": bool(args.skip_fp32_reeval),
        },
        "datasets": list(datasets),
        "batch_sizes": list(args.batch_sizes),
        "rows": rows,
    }
    write_results(
        artifacts_dir / E2E_JSON_NAME,
        artifacts_dir / E2E_CSV_NAME,
        payload,
        rows,
        E2E_FIELDS,
        overwrite=args.overwrite,
    )
    print_e2e_table(rows)
    print(f"\nEnd-to-end benchmark written to {artifacts_dir / E2E_JSON_NAME}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = (
        list(DATASET_META) if args.datasets == "all" else [args.datasets]
    )
    try:
        validate_cli_settings(args)
        if not torch.cuda.is_available():
            raise RuntimeError("benchmark.py requires a CUDA GPU")
        device = torch.device("cuda")
        print(
            f"device: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
            f"cuda {torch.version.cuda} | suite={args.suite} | seed={args.seed}"
        )
        validate_outputs(args)
        contexts: dict[str, dict[str, Any]] = {}
        if args.suite in ("all", "e2e"):
            contexts = preflight_check(datasets, args)

        if args.suite in ("all", "micro"):
            _run_micro_suite(args, device)
        if args.suite in ("all", "e2e"):
            _run_e2e_suite(args, device, datasets, contexts)
    except Exception as error:  # noqa: BLE001 - report benchmark failures cleanly
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
