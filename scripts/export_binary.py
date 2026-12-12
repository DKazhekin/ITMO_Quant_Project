#!/usr/bin/env python3
"""Export binary QAT checkpoints to packed uint32/fp16 format and evaluate Triton W1A1 inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from itmo_quant.models import BINARY_MODES
from itmo_quant.triton_kernels import (
    TritonBinaryResNet18,
    atomic_write_file,
    evaluate_triton_vs_qat,
    export_binary_checkpoint,
    load_qat_checkpoint_snapshot,
    paths_refer_to_same_file,
)

DATASET_CHOICES = ("cifar100", "speech_commands", "all")
ALL_DATASETS = ("cifar100", "speech_commands")
DEFAULT_SEED = 42


def parse_modes(raw: str) -> list[str]:
    """Parse ``--modes`` as ``'all'`` or a comma-separated list of binary modes."""
    cleaned = raw.strip()
    if cleaned == "all":
        return list(BINARY_MODES)

    modes: list[str] = []
    for item in cleaned.split(","):
        mode = item.strip()
        if not mode:
            continue
        if mode not in BINARY_MODES:
            allowed = ", ".join((*BINARY_MODES, "all"))
            raise argparse.ArgumentTypeError(f"invalid mode {mode!r}; expected one of {allowed}")
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise argparse.ArgumentTypeError("at least one mode must be specified")
    return modes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pack BinaryCIFARResNet18 QAT checkpoints into uint32/fp16 format and verify "
            "TritonBinaryResNet18 test-set accuracy and logit agreement."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="path to a single QAT checkpoint (.pt) to export and evaluate",
    )
    parser.add_argument(
        "--all-from-runs",
        action="store_true",
        help="discover and export all available binary QAT runs matching --dataset/--modes/--seed",
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="all",
        help="dataset to export/evaluate (or override when using --checkpoint)",
    )
    parser.add_argument(
        "--modes",
        type=parse_modes,
        default=list(BINARY_MODES),
        help="comma-separated list of modes (trained,random_frozen_all,random_train_bn) or 'all'",
    )
    parser.add_argument("--data-dir", default="./data", help="dataset directory")
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="root directory containing QAT run checkpoints",
    )
    parser.add_argument("--run-dir", default="./runs", help="root run directory with metrics.json")
    parser.add_argument(
        "--output-dir",
        default="./checkpoints/packed",
        help="directory where packed uint32/fp16 checkpoints are written",
    )
    parser.add_argument(
        "--results-output",
        default="./artifacts/triton_eval_summary.json",
        help="path to write structured JSON export and evaluation summary",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "run seed used for discovery/loaders (defaults to checkpoint metadata seed in "
            "--checkpoint mode, or 42 otherwise)"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256, help="evaluation batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="dataloader worker count")
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cuda', or a specific CUDA device such as 'cuda:0'",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="export packed checkpoints without running GPU evaluation",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing packed checkpoint files and results JSON if present",
    )
    return parser.parse_args(argv)


def resolve_device(name: str, skip_eval: bool) -> torch.device:
    if skip_eval:
        return torch.device("cpu")
    if name == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for Triton W1A1 evaluation (pass --skip-eval to export on CPU)"
            )
        return torch.device("cuda")
    device = torch.device(name)
    if device.type != "cuda":
        raise RuntimeError("TritonBinaryResNet18 evaluation requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def infer_dataset(
    raw_ckpt: dict[str, Any],
    in_channels: int,
    num_classes: int,
    dataset_arg: str,
) -> str | None:
    if dataset_arg != "all":
        return dataset_arg
    meta_dataset = raw_ckpt.get("metadata", {}).get("dataset")
    if meta_dataset in ALL_DATASETS:
        return str(meta_dataset)
    if in_channels == 3 and num_classes == 100:
        return "cifar100"
    if in_channels == 1 and num_classes == 12:
        return "speech_commands"
    return None


def extract_checkpoint_seed(raw_ckpt: dict[str, Any]) -> int | None:
    meta_seed = raw_ckpt.get("metadata", {}).get("seed")
    if isinstance(meta_seed, int) and not isinstance(meta_seed, bool):
        return meta_seed
    return None


def resolve_entry_seed(raw_ckpt: dict[str, Any], cli_seed: int | None) -> tuple[int | None, int]:
    """Return ``(checkpoint_seed, eval_seed)`` for an exported checkpoint."""
    checkpoint_seed = extract_checkpoint_seed(raw_ckpt)
    if cli_seed is not None:
        return checkpoint_seed, int(cli_seed)
    return checkpoint_seed, (checkpoint_seed if checkpoint_seed is not None else DEFAULT_SEED)


def build_test_loader(dataset: str, args: argparse.Namespace, seed: int) -> Any:
    if dataset == "cifar100":
        from itmo_quant.data import get_cifar100_dataloaders

        _, _, test_loader = get_cifar100_dataloaders(
            args.data_dir,
            eval_batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=seed,
        )
        return test_loader
    if dataset == "speech_commands":
        from itmo_quant.data import get_speech_commands_dataloaders

        _, _, test_loader = get_speech_commands_dataloaders(
            args.data_dir,
            eval_batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=seed,
        )
        return test_loader
    raise ValueError(f"unsupported dataset {dataset!r}")


def _resolve_run_checkpoint(
    dataset: str,
    mode: str,
    seed: int,
    checkpoint_dir: Path,
    run_dir: Path,
) -> Path | None:
    run_id = f"bin_{mode}_{dataset}_seed{seed}"
    direct_ckpt = checkpoint_dir / run_id / "best.pt"
    if direct_ckpt.is_file():
        return direct_ckpt

    metrics_path = run_dir / run_id / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        recorded = metrics.get("checkpoint_path")
        if recorded:
            candidate = Path(recorded)
            if candidate.is_file():
                return candidate
    return None


def discover_targets(args: argparse.Namespace, discovery_seed: int) -> list[dict[str, Any]]:
    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        run_id = ckpt_path.parent.name if ckpt_path.name == "best.pt" else ckpt_path.stem
        return [
            {
                "run_id": run_id,
                "dataset": None if args.dataset == "all" else args.dataset,
                "mode": None,
                "checkpoint_path": ckpt_path,
            }
        ]

    datasets = list(ALL_DATASETS) if args.dataset == "all" else [args.dataset]
    checkpoint_dir = Path(args.checkpoint_dir)
    run_dir = Path(args.run_dir)

    targets: list[dict[str, Any]] = []
    missing: list[str] = []
    for dataset in datasets:
        for mode in args.modes:
            run_id = f"bin_{mode}_{dataset}_seed{discovery_seed}"
            found = _resolve_run_checkpoint(dataset, mode, discovery_seed, checkpoint_dir, run_dir)
            if found is None:
                missing.append(run_id)
                continue
            targets.append(
                {
                    "run_id": run_id,
                    "dataset": dataset,
                    "mode": mode,
                    "checkpoint_path": found,
                }
            )

    if missing and not args.all_from_runs:
        raise FileNotFoundError("missing QAT checkpoint(s): " + ", ".join(missing))
    if not targets:
        raise FileNotFoundError(
            f"no matching QAT checkpoints found under {checkpoint_dir} or {run_dir}"
        )
    if missing:
        print(f"warning: skipping missing runs: {', '.join(missing)}", file=sys.stderr)
    return targets


def _validate_io_paths(
    targets: list[dict[str, Any]],
    output_dir: Path,
    results_path: Path,
    *,
    overwrite: bool,
) -> tuple[list[Path], list[Path]]:
    """Validate all input/output paths before writing anything to disk."""
    input_paths: list[Path] = [Path(target["checkpoint_path"]) for target in targets]
    for inp in input_paths:
        if paths_refer_to_same_file(results_path, inp):
            raise ValueError(
                f"refusing to overwrite input checkpoint with results file: {results_path}"
            )

    planned_packed: list[Path] = []
    for target in targets:
        packed_path = output_dir / f"{target['run_id']}_packed.pt"
        for inp in input_paths:
            if paths_refer_to_same_file(packed_path, inp):
                raise ValueError(f"refusing to overwrite input checkpoint: {packed_path}")
        if paths_refer_to_same_file(packed_path, results_path):
            raise ValueError(f"conflicting packed and results output path: {packed_path}")
        for prev in planned_packed:
            if paths_refer_to_same_file(packed_path, prev):
                raise ValueError(f"conflicting packed output path: {packed_path}")
        planned_packed.append(packed_path)

    if not overwrite:
        existing: list[str] = [str(p) for p in planned_packed if p.exists()]
        if results_path.exists():
            existing.append(str(results_path))
        if existing:
            raise FileExistsError(
                "existing output file(s) found (pass --overwrite to replace): "
                + ", ".join(existing)
            )

    return planned_packed, input_paths


def _format_mb(nbytes: int | None) -> str:
    if nbytes is None:
        return "n/a"
    return f"{nbytes / (1024 * 1024):.2f}MB"


def print_summary_table(entries: list[dict[str, Any]]) -> None:
    header = (
        f"{'dataset':<17}{'mode':<20}{'QAT':>9}{'packed':>9}{'ratio':>8}"
        f"{'QAT Top1':>10}{'Tri Top1':>10}{'diff':>8}{'agree':>9}{'max|d|':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for entry in entries:
        size_stats = entry["size_stats"]
        ratio = size_stats.get("file_compression_ratio")
        ratio_str = f"{ratio:.1f}x" if ratio is not None else "n/a"
        eval_res = entry.get("eval")
        if eval_res is not None:
            qat_top1 = f"{eval_res['qat_fp32']['top1']:.2f}%"
            tri_top1 = f"{eval_res['triton_w1a1']['top1']:.2f}%"
            diff_str = f"{eval_res['top1_diff_pp']:+.2f}pp"
            agree_str = f"{eval_res['prediction_agreement_pct']:.2f}%"
            max_diff = f"{eval_res['max_logit_abs_diff']:.4f}"
        else:
            qat_top1 = tri_top1 = diff_str = agree_str = max_diff = "n/a"

        print(
            f"{entry.get('dataset') or 'unknown'!s:<17}"
            f"{entry.get('mode') or 'unknown'!s:<20}"
            f"{_format_mb(size_stats.get('qat_checkpoint_bytes')):>9}"
            f"{_format_mb(size_stats.get('packed_checkpoint_bytes')):>9}"
            f"{ratio_str:>8}"
            f"{qat_top1:>10}"
            f"{tri_top1:>10}"
            f"{diff_str:>8}"
            f"{agree_str:>9}"
            f"{max_diff:>9}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        device = resolve_device(args.device, args.skip_eval)
        discovery_seed = DEFAULT_SEED if args.seed is None else int(args.seed)
        targets = discover_targets(args, discovery_seed)

        output_dir = Path(args.output_dir)
        results_path = Path(args.results_output)
        planned_packed, input_paths = _validate_io_paths(
            targets,
            output_dir,
            results_path,
            overwrite=args.overwrite,
        )

        loader_cache: dict[tuple[str, int], Any] = {}
        entries: list[dict[str, Any]] = []
        structured: dict[str, dict[str, dict[str, Any]]] = {}

        for target, packed_path in zip(targets, planned_packed, strict=True):
            run_id = target["run_id"]
            ckpt_path: Path = target["checkpoint_path"]

            # Read and deserialize each source checkpoint exactly once.
            qat_model, raw_ckpt, sha256_hex, qat_bytes = load_qat_checkpoint_snapshot(
                ckpt_path,
                mode=target["mode"],
                map_location="cpu",
            )
            checkpoint_seed, eval_seed = resolve_entry_seed(raw_ckpt, args.seed)
            dataset = target["dataset"] or infer_dataset(
                raw_ckpt,
                qat_model.in_channels,
                qat_model.num_classes,
                args.dataset,
            )
            mode = qat_model.mode

            export_info = export_binary_checkpoint(
                qat_model,
                packed_path,
                overwrite=args.overwrite,
                source_checkpoint_path=ckpt_path,
                source_checkpoint_sha256=sha256_hex,
                qat_checkpoint_bytes=qat_bytes,
                forbidden_inputs=input_paths,
            )
            size_stats = export_info["size_stats"]
            print(
                f"\n== {run_id}: exported {ckpt_path} -> {packed_path} "
                f"({_format_mb(size_stats['qat_checkpoint_bytes'])} -> "
                f"{_format_mb(size_stats['packed_checkpoint_bytes'])}, "
                f"{size_stats['file_compression_ratio']:.2f}x file / "
                f"{size_stats['binary_conv_compression_ratio']:.1f}x binary convs)"
            )

            eval_metrics: dict[str, Any] | None = None
            if not args.skip_eval:
                if dataset is None:
                    raise ValueError(
                        f"cannot infer dataset for {ckpt_path}; "
                        "pass --dataset explicitly or --skip-eval"
                    )
                cache_key = (dataset, eval_seed)
                if cache_key not in loader_cache:
                    loader_cache[cache_key] = build_test_loader(dataset, args, eval_seed)
                test_loader = loader_cache[cache_key]

                # Build Triton model directly from the in-memory packed state without re-reading disk.
                triton_model = TritonBinaryResNet18.from_packed_state(
                    export_info["packed_checkpoint"],
                    device=device,
                )
                eval_metrics = evaluate_triton_vs_qat(
                    qat_model,
                    triton_model,
                    test_loader,
                    device=device,
                )
                print(
                    f"   QAT FP32 top1={eval_metrics['qat_fp32']['top1']:.2f}% | "
                    f"Triton W1A1 top1={eval_metrics['triton_w1a1']['top1']:.2f}% "
                    f"({eval_metrics['top1_diff_pp']:+.2f}pp) | "
                    f"agreement={eval_metrics['prediction_agreement_pct']:.2f}% | "
                    f"max_logit_diff={eval_metrics['max_logit_abs_diff']:.4f}"
                )

            entry = {
                "run_id": run_id,
                "dataset": dataset,
                "mode": mode,
                "seed": eval_seed,
                "checkpoint_seed": checkpoint_seed,
                "eval_seed": eval_seed,
                "qat_checkpoint_path": str(ckpt_path),
                "packed_checkpoint_path": str(packed_path),
                "packed_checkpoint_sha256": export_info["packed_checkpoint_sha256"],
                "source_checkpoint_sha256": export_info["metadata"]["source_checkpoint_sha256"],
                "size_stats": size_stats,
                "eval": eval_metrics,
            }
            entries.append(entry)
            ds_key = dataset or "unknown"
            structured.setdefault(ds_key, {})[mode] = entry

        summary_seed = (
            entries[0]["eval_seed"]
            if (args.seed is None and len(entries) == 1)
            else discovery_seed
        )
        summary = {
            "seed": summary_seed,
            "device": str(device),
            "skip_eval": bool(args.skip_eval),
            "entries": entries,
            "results": structured,
        }
        payload = json.dumps(summary, indent=2)
        atomic_write_file(
            results_path,
            lambda tmp: tmp.write_text(payload, encoding="utf-8"),
            overwrite=args.overwrite,
            forbidden_inputs=[*input_paths, *planned_packed],
        )
    except Exception as error:  # noqa: BLE001 - report export or evaluation failures cleanly
        print(f"error: {error}", file=sys.stderr)
        return 1

    print_summary_table(entries)
    print(f"\nSummary written to {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
