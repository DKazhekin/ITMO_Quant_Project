"""Tests for the GPU benchmark and plotting scripts.

All tests run on CPU: GPU measurement helpers are exercised through their pure
statistics/serialization paths, and the plotting pipeline is driven with small
synthetic artifacts written to ``tmp_path``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
FIGURE_NAMES = (
    "training_curves.png",
    "ablation_accuracy.png",
    "microbench_layers.png",
    "e2e_latency_throughput.png",
    "quality_vs_efficiency.png",
)


def _load_script(module_name: str, filename: str) -> ModuleType:
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load_script("itmo_quant_benchmark_script", "benchmark.py")
plot_results = _load_script("itmo_quant_plot_results_script", "plot_results.py")


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


def test_benchmark_default_arguments() -> None:
    args = benchmark.parse_args([])
    assert args.suite == "all"
    assert args.datasets == "all"
    assert args.batch_sizes == [1, 8, 32, 128]
    assert args.warmup == 25
    assert args.repeats == 100
    assert args.seed == 42
    assert args.checkpoint_dir == "./checkpoints"
    assert args.packed_dir == "./checkpoints/packed"
    assert args.run_dir == "./runs"
    assert args.artifacts_dir == "./artifacts"
    assert args.data_dir == "./data"
    assert args.skip_fp32_reeval is False
    assert args.allow_short_warmup is False
    assert args.overwrite is False


def test_benchmark_argument_overrides() -> None:
    args = benchmark.parse_args(
        [
            "--suite",
            "micro",
            "--datasets",
            "cifar100",
            "--batch-sizes",
            "2,4,16",
            "--warmup",
            "3",
            "--repeats",
            "7",
            "--seed",
            "7",
            "--checkpoint-dir",
            "/tmp/ckpt",
            "--packed-dir",
            "/tmp/packed",
            "--run-dir",
            "/tmp/runs",
            "--artifacts-dir",
            "/tmp/artifacts",
            "--data-dir",
            "/tmp/data",
            "--skip-fp32-reeval",
            "--allow-short-warmup",
            "--overwrite",
        ]
    )
    assert args.suite == "micro"
    assert args.datasets == "cifar100"
    assert args.batch_sizes == [2, 4, 16]
    assert args.warmup == 3
    assert args.repeats == 7
    assert args.seed == 7
    assert args.checkpoint_dir == "/tmp/ckpt"
    assert args.packed_dir == "/tmp/packed"
    assert args.run_dir == "/tmp/runs"
    assert args.artifacts_dir == "/tmp/artifacts"
    assert args.data_dir == "/tmp/data"
    assert args.skip_fp32_reeval is True
    assert args.allow_short_warmup is True
    assert args.overwrite is True


@pytest.mark.parametrize("raw", ["", ",", "1,abc", "0", "-4", "1,,x"])
def test_benchmark_rejects_invalid_batch_sizes(raw: str) -> None:
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--batch-sizes", raw])


def test_batch_sizes_preserve_order_and_drop_duplicates() -> None:
    assert benchmark.parse_batch_sizes(" 128, 1, 128, 8 ") == [128, 1, 8]


def test_plot_default_arguments() -> None:
    args = plot_results.parse_args([])
    assert args.run_dir == "./runs"
    assert args.artifacts_dir == "./artifacts"
    assert args.output_dir == "./docs/figures"
    assert args.seed == 42
    assert args.dpi == 200


def test_plot_argument_overrides() -> None:
    args = plot_results.parse_args(
        [
            "--run-dir",
            "/tmp/runs",
            "--artifacts-dir",
            "/tmp/artifacts",
            "--output-dir",
            "/tmp/figures",
            "--seed",
            "3",
            "--dpi",
            "150",
        ]
    )
    assert args.run_dir == "/tmp/runs"
    assert args.artifacts_dir == "/tmp/artifacts"
    assert args.output_dir == "/tmp/figures"
    assert args.seed == 3
    assert args.dpi == 150


# ---------------------------------------------------------------------------
# Statistics and serialization
# ---------------------------------------------------------------------------


def test_summarize_latency_statistics() -> None:
    stats = benchmark.summarize_latency([1.0, 2.0, 3.0, 4.0])
    assert stats["p50_ms"] == pytest.approx(2.5)
    assert stats["p25_ms"] == pytest.approx(1.75)
    assert stats["p75_ms"] == pytest.approx(3.25)
    assert stats["mean_ms"] == pytest.approx(2.5)
    assert stats["min_ms"] == pytest.approx(1.0)
    assert stats["max_ms"] == pytest.approx(4.0)


def test_summarize_latency_rejects_bad_samples() -> None:
    with pytest.raises(ValueError):
        benchmark.summarize_latency([])
    with pytest.raises(ValueError):
        benchmark.summarize_latency([1.0, float("nan")])


def test_measure_cuda_fn_validates_iteration_counts() -> None:
    with pytest.raises(ValueError):
        benchmark.measure_cuda_fn(lambda: None, warmup=-1, repeats=1)
    with pytest.raises(ValueError):
        benchmark.measure_cuda_fn(lambda: None, warmup=1, repeats=0)


def test_rows_to_csv_handles_optional_values() -> None:
    rows = [
        {"variant": "pytorch_fp32", "p50_ms": 1.23456789, "bitpack_share_pct": None},
        {"variant": "triton_w1a1_total", "p50_ms": 0.5, "bitpack_share_pct": 42.0},
    ]
    text = benchmark.rows_to_csv(rows, benchmark.MICRO_FIELDS)
    lines = text.splitlines()
    assert lines[0].startswith("layer,batch_size,in_channels")
    assert "pytorch_fp32,1.23" in lines[1] or "pytorch_fp32,1.23457" in lines[1]
    assert lines[1].endswith(",")
    assert "42" in lines[2]


def test_write_results_is_atomic_and_no_clobber(tmp_path: Path) -> None:
    json_path = tmp_path / "out" / "summary.json"
    csv_path = tmp_path / "out" / "summary.csv"
    rows = [{"layer": "stage1", "batch_size": 1, "variant": "pytorch_fp32", "p50_ms": 1.5}]
    payload = {"metadata": {"gpu_name": "synthetic"}, "rows": rows}

    benchmark.write_results(
        json_path,
        csv_path,
        payload,
        rows,
        benchmark.MICRO_FIELDS,
        overwrite=False,
    )
    assert not list((tmp_path / "out").glob("*.tmp"))
    assert json.loads(json_path.read_text(encoding="utf-8")) == payload
    assert "pytorch_fp32" in csv_path.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        benchmark.write_results(
            json_path,
            csv_path,
            payload,
            rows,
            benchmark.MICRO_FIELDS,
            overwrite=False,
        )

    updated_payload = {"metadata": {"gpu_name": "synthetic"}, "rows": []}
    benchmark.write_results(
        json_path,
        csv_path,
        updated_payload,
        [],
        benchmark.MICRO_FIELDS,
        overwrite=True,
    )
    assert json.loads(json_path.read_text(encoding="utf-8")) == updated_payload


def test_validate_outputs_requires_overwrite(tmp_path: Path) -> None:
    args = benchmark.parse_args(
        ["--suite", "micro", "--artifacts-dir", str(tmp_path)]
    )
    benchmark.validate_outputs(args)
    (tmp_path / benchmark.MICRO_JSON_NAME).write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        benchmark.validate_outputs(args)
    benchmark.validate_outputs(
        benchmark.parse_args(
            ["--suite", "micro", "--artifacts-dir", str(tmp_path), "--overwrite"]
        )
    )


def test_validate_cli_settings_requires_real_profiling_lengths() -> None:
    benchmark.validate_cli_settings(benchmark.parse_args([]))
    short = benchmark.parse_args(["--warmup", "3", "--repeats", "5"])
    with pytest.raises(ValueError):
        benchmark.validate_cli_settings(short)
    with pytest.raises(ValueError):
        benchmark.validate_cli_settings(benchmark.parse_args(["--warmup", "30", "--repeats", "5"]))
    with pytest.raises(ValueError):
        benchmark.validate_cli_settings(benchmark.parse_args(["--warmup", "3", "--repeats", "50"]))
    benchmark.validate_cli_settings(
        benchmark.parse_args(["--warmup", "3", "--repeats", "5", "--allow-short-warmup"])
    )


def test_summary_seed_and_entry_seed_validation() -> None:
    benchmark.validate_summary_seed({"seed": 42}, "summary", 42)
    benchmark.validate_summary_seed({"metadata": {"seed": 42}}, "summary", 42)
    assert benchmark._entry_seed({"eval_seed": 42}) == 42
    assert benchmark._entry_seed({"checkpoint_seed": 42}) == 42
    assert benchmark._entry_seed({"seed": 42}) == 42
    assert benchmark._entry_seed({}) is None
    with pytest.raises(ValueError):
        benchmark.validate_summary_seed({"seed": 7}, "summary", 42)
    with pytest.raises(ValueError):
        benchmark.validate_summary_seed({}, "summary", 42)


def test_save_fp16_checkpoint_writes_real_half_precision_file(tmp_path: Path) -> None:
    from torch import nn

    model = nn.Sequential(nn.Linear(64, 64)).half()
    path = benchmark._save_fp16_checkpoint(
        model,
        tmp_path / "packed" / "fp16_x.pt",
        overwrite=False,
    )
    assert path.is_file()
    assert path.stat().st_size > 0
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert all(tensor.dtype == torch.float16 for tensor in loaded.values())

    with pytest.raises(FileExistsError):
        benchmark._save_fp16_checkpoint(model, path, overwrite=False)
    benchmark._save_fp16_checkpoint(model, path, overwrite=True)


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"itmo-quant")
    assert benchmark._sha256_file(path) == hashlib.sha256(b"itmo-quant").hexdigest()


def test_write_results_rolls_back_when_second_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    json_path = tmp_path / "out" / "summary.json"
    csv_path = tmp_path / "out" / "summary.csv"
    rows = [{"layer": "stage1", "batch_size": 1, "variant": "pytorch_fp32", "p50_ms": 1.5}]
    payload = {"seed": 42, "metadata": {"gpu_name": "synthetic"}, "rows": rows}

    real_link = os.link
    calls = {"count": 0}

    def _flaky_link(src: object, dst: object, *args: object, **kwargs: object) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated second publish failure")
        real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(benchmark.os, "link", _flaky_link)
    with pytest.raises(OSError):
        benchmark.write_results(
            json_path,
            csv_path,
            payload,
            rows,
            benchmark.MICRO_FIELDS,
            overwrite=False,
        )

    assert calls["count"] == 2
    assert not json_path.exists()
    assert not csv_path.exists()
    assert [path for path in (tmp_path / "out").iterdir() if path.suffix == ".tmp"] == []


def test_write_results_overwrite_restores_json_when_csv_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    json_path = out_dir / "summary.json"
    csv_path = out_dir / "summary.csv"
    json_path.write_text('{"old": true}', encoding="utf-8")
    csv_path.write_text("old,csv\n", encoding="utf-8")

    rows = [{"layer": "stage1", "batch_size": 1, "variant": "pytorch_fp32", "p50_ms": 1.5}]
    payload = {"seed": 42, "metadata": {"gpu_name": "synthetic"}, "rows": rows}

    real_replace = os.replace
    calls = {"count": 0}

    def _flaky_replace(src: object, dst: object, *args: object, **kwargs: object) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated csv publish failure")
        real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(benchmark.os, "replace", _flaky_replace)
    with pytest.raises(OSError):
        benchmark.write_results(
            json_path,
            csv_path,
            payload,
            rows,
            benchmark.MICRO_FIELDS,
            overwrite=True,
        )

    assert json_path.read_text(encoding="utf-8") == '{"old": true}'
    assert csv_path.read_text(encoding="utf-8") == "old,csv\n"
    assert [path for path in out_dir.iterdir() if path.suffix in {".tmp", ".bak"}] == []


def _build_benchmark_fixture(
    tmp_path: Path,
) -> tuple[argparse.Namespace, Path]:
    """Create real CPU checkpoints, packed files, and summaries for preflight tests."""
    from itmo_quant.models import BinaryCIFARResNet18, CIFARResNet18
    from itmo_quant.triton_kernels import export_binary_checkpoint

    checkpoint_dir = tmp_path / "checkpoints"
    packed_dir = checkpoint_dir / "packed"
    run_dir = tmp_path / "runs"
    artifacts_dir = tmp_path / "artifacts"
    (checkpoint_dir / "fp_cifar100_seed42").mkdir(parents=True)
    (run_dir / "fp_cifar100_seed42").mkdir(parents=True)
    artifacts_dir.mkdir(parents=True)

    fp_model = CIFARResNet18(3, 100)
    fp_path = checkpoint_dir / "fp_cifar100_seed42" / "best.pt"
    torch.save(
        {
            "model_state_dict": fp_model.state_dict(),
            "config": {"seed": 42},
            "metadata": {"seed": 42, "dataset": "cifar100"},
        },
        fp_path,
    )
    _write_json(
        run_dir / "fp_cifar100_seed42" / "metrics.json",
        {
            "test_fp32": {"top1": 70.0},
            "test_fp16": {"top1": 69.9},
            "checkpoint_size_bytes": fp_path.stat().st_size,
            "config": {"seed": 42},
            "metadata": {"seed": 42},
        },
    )

    qat_model = BinaryCIFARResNet18(3, 100, mode="trained")
    qat_state = qat_model.state_dict()
    entries: dict[str, object] = {}
    for mode, top1 in (
        ("trained", 65.5),
        ("random_frozen_all", 18.0),
        ("random_train_bn", 40.0),
    ):
        qat_path = checkpoint_dir / f"bin_{mode}_cifar100_seed42" / "best.pt"
        qat_path.parent.mkdir(parents=True)
        torch.save(
            {
                "model_state_dict": qat_state,
                "metadata": {"dataset": "cifar100", "mode": mode, "seed": 42},
            },
            qat_path,
        )
        packed_path = packed_dir / f"packed_bin_{mode}_cifar100_seed42.pt"
        export_binary_checkpoint(qat_path, packed_path, mode=mode)
        entries[mode] = {
            "dataset": "cifar100",
            "mode": mode,
            "seed": 42,
            "eval_seed": 42,
            "checkpoint_seed": 42,
            "qat_checkpoint_path": str(qat_path),
            "packed_checkpoint_path": str(packed_path),
            "source_checkpoint_sha256": benchmark._sha256_file(qat_path),
            "packed_checkpoint_sha256": benchmark._sha256_file(packed_path),
            "eval": {
                "qat_fp32": {"top1": top1 + 0.1},
                "triton_w1a1": {"top1": top1},
            },
            "size_stats": {
                "file_compression_ratio": 20.0,
                "binary_conv_compression_ratio": 32.0,
            },
        }

    triton_path = artifacts_dir / "triton_eval_summary.json"
    _write_json(
        triton_path,
        {"seed": 42, "results": {"cifar100": entries}},
    )
    _write_json(
        artifacts_dir / "training_matrix_summary.json",
        {"seed": 42, "results": {"cifar100": {"trained": {"test_top1": 65.5}}}},
    )
    args = benchmark.parse_args(
        [
            "--seed",
            "42",
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--packed-dir",
            str(packed_dir),
            "--run-dir",
            str(run_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--skip-fp32-reeval",
        ]
    )
    return args, triton_path


def test_preflight_validates_seed_and_checkpoint_provenance(tmp_path: Path) -> None:
    args, triton_path = _build_benchmark_fixture(tmp_path)
    contexts = benchmark.preflight_check(["cifar100"], args)
    context = contexts["cifar100"]
    assert context["qat_eval_top1"] == pytest.approx(65.6)
    assert context["triton"]["trained"]["triton_top1"] == pytest.approx(65.5)
    assert context["triton"]["trained"]["packed_path"].is_file()

    original = json.loads(triton_path.read_text(encoding="utf-8"))

    def _mutated(mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(json.dumps(original))
        mutator(payload)
        return payload

    def _trained(payload: dict[str, Any]) -> dict[str, Any]:
        return payload["results"]["cifar100"]["trained"]

    _write_json(triton_path, _mutated(lambda payload: payload.update({"seed": 7})))
    with pytest.raises(ValueError, match="seed"):
        benchmark.preflight_check(["cifar100"], args)

    _write_json(
        triton_path,
        _mutated(lambda payload: _trained(payload).update({"eval_seed": 7})),
    )
    with pytest.raises(ValueError, match="eval_seed"):
        benchmark.preflight_check(["cifar100"], args)

    _write_json(
        triton_path,
        _mutated(lambda payload: _trained(payload).update({"checkpoint_seed": 7})),
    )
    with pytest.raises(ValueError, match="checkpoint_seed"):
        benchmark.preflight_check(["cifar100"], args)

    _write_json(
        triton_path,
        _mutated(
            lambda payload: _trained(payload).update({"source_checkpoint_sha256": "0" * 64})
        ),
    )
    with pytest.raises(ValueError, match="stale"):
        benchmark.preflight_check(["cifar100"], args)

    _write_json(
        triton_path,
        _mutated(
            lambda payload: _trained(payload).update({"packed_checkpoint_sha256": "0" * 64})
        ),
    )
    with pytest.raises(ValueError, match="packed_checkpoint_sha256"):
        benchmark.preflight_check(["cifar100"], args)

    _write_json(
        triton_path,
        _mutated(lambda payload: _trained(payload).update({"packed_checkpoint_sha256": ""})),
    )
    with pytest.raises(ValueError, match="empty"):
        benchmark.preflight_check(["cifar100"], args)


def test_preflight_refuses_existing_fp16_checkpoint_without_overwrite(tmp_path: Path) -> None:
    args, _triton_path = _build_benchmark_fixture(tmp_path)
    fp16_path = Path(args.packed_dir) / "fp16_cifar100_seed42.pt"
    fp16_path.write_bytes(b"stale")

    with pytest.raises(FileExistsError, match="FP16 checkpoint"):
        benchmark.preflight_check(["cifar100"], args)

    args.overwrite = True
    contexts = benchmark.preflight_check(["cifar100"], args)
    assert "cifar100" in contexts


def test_preflight_check_lists_missing_inputs(tmp_path: Path) -> None:
    args = benchmark.parse_args(
        [
            "--seed",
            "42",
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--packed-dir",
            str(tmp_path / "packed"),
            "--run-dir",
            str(tmp_path / "runs"),
            "--artifacts-dir",
            str(tmp_path / "artifacts"),
        ]
    )
    with pytest.raises(FileNotFoundError) as error:
        benchmark.preflight_check(["cifar100"], args)
    message = str(error.value)
    assert "training_matrix_summary.json" in message
    assert "fp_cifar100_seed42" in message


# ---------------------------------------------------------------------------
# Synthetic plotting pipeline
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_history(path: Path, dataset_index: int, mode_index: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("epoch", "lr", "train_loss", "train_top1", "val_loss", "val_top1", "epoch_time_sec")
        )
        for epoch in range(1, 6):
            writer.writerow(
                (
                    epoch,
                    0.1 / epoch,
                    2.0 - 0.1 * epoch + 0.05 * mode_index,
                    10.0 * epoch,
                    1.8 - 0.1 * epoch,
                    5.0 * epoch + dataset_index + mode_index,
                    1.0,
                )
            )


DATASET_PENALTY = {"cifar100": 0.0, "speech_commands": 2.5}


def _synthetic_triton_summary(dataset: str) -> dict[str, object]:
    penalty = DATASET_PENALTY[dataset]
    accuracies = {
        "trained": 65.5 - penalty,
        "random_train_bn": 40.0 - penalty,
        "random_frozen_all": 18.0 - penalty,
    }
    results: dict[str, object] = {}
    for mode, top1 in accuracies.items():
        results[mode] = {
            "dataset": dataset,
            "mode": mode,
            "seed": 42,
            "eval_seed": 42,
            "eval": {
                "qat_fp32": {"top1": top1 + 0.05},
                "triton_w1a1": {"top1": top1},
            },
            "size_stats": {
                "packed_checkpoint_bytes": 2_621_440,
                "file_compression_ratio": 16.0,
                "binary_conv_compression_ratio": 32.0,
            },
        }
    return {"seed": 42, "results": {dataset: results}}


def _synthetic_microbench_rows() -> list[dict[str, object]]:
    base = {
        "pytorch_fp32": 1.0,
        "pytorch_fp16": 0.5,
        "pytorch_qat": 0.9,
        "triton_w1a1_total": 0.8,
        "triton_w1a1_conv_only": 0.6,
        "triton_bitpack_only": 0.2,
    }
    rows: list[dict[str, object]] = []
    for layer_index, layer in enumerate(benchmark.MICRO_LAYER_SHAPES):
        name, c_in, c_out, height, width, stride = layer
        for batch_size in (1, 8, 32, 128):
            for variant in benchmark.MICRO_VARIANTS:
                p50 = base[variant] * (1.0 + 0.1 * layer_index) * (1.0 + 0.05 * batch_size)
                rows.append(
                    {
                        "layer": name,
                        "batch_size": batch_size,
                        "in_channels": c_in,
                        "out_channels": c_out,
                        "height": height,
                        "width": width,
                        "stride": stride,
                        "variant": variant,
                        "p50_ms": p50,
                        "p25_ms": p50 * 0.95,
                        "p75_ms": p50 * 1.05,
                        "mean_ms": p50,
                        "min_ms": p50 * 0.9,
                        "max_ms": p50 * 1.2,
                        "peak_vram_mb": 10.0 + batch_size,
                        "allocated_after_mb": 5.0,
                        "throughput_sps": batch_size * 1000.0 / p50,
                        "bitpack_share_pct": 25.0,
                        "speedup_vs_fp32": 1.0,
                        "speedup_vs_fp16": 1.0,
                        "speedup_vs_qat": 1.0,
                    }
                )
    return rows


def _synthetic_e2e_rows() -> list[dict[str, object]]:
    profile = {
        "pytorch_fp32": (10.0, 70.0, 41.9),
        "pytorch_fp16": (4.0, 69.9, 21.0),
        "pytorch_qat_trained": (8.0, 65.5, 41.9),
        "triton_w1a1_trained": (6.0, 65.4, 2.5),
        "triton_w1a1_random_frozen_all": (6.2, 18.0, 2.5),
        "triton_w1a1_random_train_bn": (6.1, 40.0, 2.5),
    }
    rows: list[dict[str, object]] = []
    for dataset in plot_results.DATASET_ORDER:
        penalty = DATASET_PENALTY[dataset]
        latency_scale = 1.0 if dataset == "cifar100" else 1.15
        size_scale = 1.0 if dataset == "cifar100" else 0.85
        for batch_size in (1, 8, 32, 128):
            for variant, (base_ms, top1, size_mb) in profile.items():
                top1 -= penalty
                size_mb *= size_scale
                p50 = base_ms * latency_scale * (1.0 + 0.2 * batch_size)
                rows.append(
                    {
                        "dataset": dataset,
                        "batch_size": batch_size,
                        "variant": variant,
                        "test_top1": top1,
                        "train_reported_test_top1": top1,
                        "trainable_params": 0 if variant.startswith("triton") else 11_000_000,
                        "model_memory_mb": size_mb * 1.5,
                        "checkpoint_size_bytes": int(size_mb * 1024 * 1024),
                        "checkpoint_size_mb": size_mb,
                        "fp16_state_dict_size_mb": (
                            size_mb * 0.95 if variant == "pytorch_fp16" else None
                        ),
                        "file_compression_ratio": 16.0 if variant.startswith("triton") else None,
                        "binary_conv_compression_ratio": (
                            32.0 if variant.startswith("triton") else None
                        ),
                        "p50_ms": p50,
                        "p25_ms": p50 * 0.95,
                        "p75_ms": p50 * 1.05,
                        "mean_ms": p50,
                        "min_ms": p50 * 0.9,
                        "max_ms": p50 * 1.2,
                        "peak_vram_mb": 50.0 + batch_size,
                        "allocated_after_mb": 40.0,
                        "throughput_sps": batch_size * 1000.0 / p50,
                        "speedup_vs_fp32": 10.0 / base_ms,
                        "speedup_vs_fp16": 4.0 / base_ms,
                        "speedup_vs_qat": 8.0 / base_ms,
                    }
                )
    return rows


def _build_synthetic_inputs(tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "runs"
    artifacts_dir = tmp_path / "artifacts"
    run_templates = (
        "fp_{dataset}_seed42",
        "bin_trained_{dataset}_seed42",
        "bin_random_train_bn_{dataset}_seed42",
        "bin_random_frozen_all_{dataset}_seed42",
    )

    matrix_results: dict[str, object] = {}
    triton_results: dict[str, object] = {}
    for dataset_index, dataset in enumerate(plot_results.DATASET_ORDER):
        for mode_index, template in enumerate(run_templates):
            _write_history(
                run_dir / template.format(dataset=dataset) / "history.csv",
                dataset_index,
                mode_index,
            )
        penalty = DATASET_PENALTY[dataset]
        _write_json(
            run_dir / f"fp_{dataset}_seed42" / "metrics.json",
            {
                "test_fp32": {"top1": 70.0 - penalty},
                "test_fp16": {"top1": 69.9 - penalty},
                "checkpoint_size_bytes": 41_943_040,
                "params": {"total": 11_000_000, "trainable": 11_000_000},
                "config": {"seed": 42},
                "metadata": {"seed": 42},
            },
        )
        matrix_results[dataset] = {
            "fp32": {"test_top1": 70.0 - penalty},
            "trained": {"test_top1": 65.5 - penalty},
            "random_train_bn": {"test_top1": 40.0 - penalty},
            "random_frozen_all": {"test_top1": 18.0 - penalty},
            "ptq": {"test_top1": 60.0 - penalty},
        }
        triton_results[dataset] = _synthetic_triton_summary(dataset)["results"][dataset]

    _write_json(
        artifacts_dir / "training_matrix_summary.json",
        {"seed": 42, "results": matrix_results},
    )
    _write_json(
        artifacts_dir / "triton_eval_summary.json",
        {"seed": 42, "results": triton_results},
    )
    _write_json(
        artifacts_dir / "microbench_layers.json",
        {
            "seed": 42,
            "metadata": {"gpu_name": "synthetic", "seed": 42},
            "batch_sizes": [1, 8, 32, 128],
            "rows": _synthetic_microbench_rows(),
        },
    )
    _write_json(
        artifacts_dir / "e2e_benchmark_summary.json",
        {
            "seed": 42,
            "metadata": {"gpu_name": "synthetic", "seed": 42},
            "batch_sizes": [1, 8, 32, 128],
            "rows": _synthetic_e2e_rows(),
        },
    )
    return run_dir, artifacts_dir


def test_plot_pipeline_generates_all_figures(tmp_path: Path) -> None:
    run_dir, artifacts_dir = _build_synthetic_inputs(tmp_path)
    figure_dir = tmp_path / "figures"

    exit_code = plot_results.main(
        [
            "--run-dir",
            str(run_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--output-dir",
            str(figure_dir),
            "--seed",
            "42",
            "--dpi",
            "80",
        ]
    )

    assert exit_code == 0
    for name in FIGURE_NAMES:
        path = figure_dir / name
        assert path.is_file(), f"missing figure {name}"
        assert path.stat().st_size > 0, f"empty figure {name}"
        assert path.read_bytes()[:8] == PNG_MAGIC, f"{name} is not a valid PNG"


def test_plot_reports_missing_inputs(tmp_path: Path) -> None:
    figure_dir = tmp_path / "figures"
    exit_code = plot_results.main(
        [
            "--run-dir",
            str(tmp_path / "missing-runs"),
            "--artifacts-dir",
            str(tmp_path / "missing-artifacts"),
            "--output-dir",
            str(figure_dir),
            "--dpi",
            "80",
        ]
    )

    assert exit_code == 1
    assert not any((figure_dir / name).exists() for name in FIGURE_NAMES)


def test_plot_rejects_summary_seed_mismatch(tmp_path: Path) -> None:
    run_dir, artifacts_dir = _build_synthetic_inputs(tmp_path)
    e2e_path = artifacts_dir / "e2e_benchmark_summary.json"
    payload = json.loads(e2e_path.read_text(encoding="utf-8"))
    payload["seed"] = 7
    _write_json(e2e_path, payload)

    figure_dir = tmp_path / "figures"
    exit_code = plot_results.main(
        [
            "--run-dir",
            str(run_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--output-dir",
            str(figure_dir),
            "--seed",
            "42",
            "--dpi",
            "80",
        ]
    )

    assert exit_code == 1
    assert (figure_dir / "microbench_layers.png").is_file()
    assert not (figure_dir / "e2e_latency_throughput.png").exists()
    assert not (figure_dir / "quality_vs_efficiency.png").exists()


def test_metrics_seed_validation() -> None:
    plot_results._validate_metrics_seed({"config": {"seed": 42}}, "metrics", 42)
    plot_results._validate_metrics_seed({"metadata": {"seed": 42}}, "metrics", 42)
    with pytest.raises(ValueError):
        plot_results._validate_metrics_seed({"config": {"seed": 7}}, "metrics", 42)
    with pytest.raises(ValueError):
        plot_results._validate_metrics_seed({}, "metrics", 42)


def test_microbench_grid_validation_rejects_missing_rows() -> None:
    rows = _synthetic_microbench_rows()
    batch_sizes = [1, 8, 32, 128]
    index = plot_results._validate_microbench_rows(rows, batch_sizes, "test figure")
    assert len(index) == len(rows)
    with pytest.raises(ValueError, match="incomplete benchmark rows"):
        plot_results._validate_microbench_rows(rows[:-1], batch_sizes, "test figure")
    without_128 = [row for row in rows if row["batch_size"] != 128]
    with pytest.raises(ValueError, match="batch sizes do not match"):
        plot_results._validate_microbench_rows(without_128, batch_sizes, "test figure")


def test_e2e_grid_validation_rejects_missing_rows() -> None:
    rows = _synthetic_e2e_rows()
    batch_sizes = [1, 8, 32, 128]
    index = plot_results._validate_e2e_rows(rows, batch_sizes, "test figure")
    assert len(index) == len(rows)
    truncated = [
        row
        for row in rows
        if not (
            row["dataset"] == "cifar100"
            and row["batch_size"] == 32
            and row["variant"] == "triton_w1a1_trained"
        )
    ]
    with pytest.raises(ValueError, match="incomplete benchmark rows"):
        plot_results._validate_e2e_rows(truncated, batch_sizes, "test figure")
    without_128 = [row for row in rows if row["batch_size"] != 128]
    with pytest.raises(ValueError, match="batch sizes do not match"):
        plot_results._validate_e2e_rows(without_128, batch_sizes, "test figure")


def test_quality_annotations_do_not_overlap(tmp_path: Path) -> None:
    run_dir, artifacts_dir = _build_synthetic_inputs(tmp_path)
    args = plot_results.parse_args(
        [
            "--run-dir",
            str(run_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--seed",
            "42",
            "--dpi",
            "80",
        ]
    )
    plot_results._style()
    figure, axes = plot_results._build_quality_figure(args)
    try:
        assert plot_results.annotation_overlap_count(figure, axes) == 0
    finally:
        plot_results.plt.close(figure)
