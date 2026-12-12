"""Packed W1A1 checkpoint export and TritonBinaryResNet18 inference module.

Exports trained or ablated ``BinaryCIFARResNet18`` models into a compact
deployment format storing only ``uint32`` packed 1-bit weights for all 16 hidden
3x3 convolutions and ``float16`` tensors for the stem, 1x1 projection
downsamples, RSign thresholds, scaling/BatchNorm factors, and MLP head.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from itmo_quant.models.binary_layers import BinaryConv2d, BiRealBasicBlock
from itmo_quant.models.resnet_bin import BINARY_MODES, BinaryCIFARResNet18
from itmo_quant.models.resnet_fp import MLPHead

from .bin_conv_implicit_gemm import binary_conv2d_triton
from .bitpack import pack_binary_weights

__all__ = [
    "PACKED_CHECKPOINT_VERSION",
    "TritonBiRealBasicBlock",
    "TritonBinaryConvBNBlock",
    "TritonBinaryResNet18",
    "atomic_write_file",
    "compute_packed_size_stats",
    "evaluate_triton_vs_qat",
    "export_binary_checkpoint",
    "load_qat_checkpoint_snapshot",
    "load_qat_model_from_checkpoint",
    "pack_binary_resnet18",
    "paths_refer_to_same_file",
    "validate_packed_checkpoint",
]

PACKED_CHECKPOINT_VERSION = 1

_TOP_LEVEL_KEYS = frozenset({"format_version", "metadata", "stem", "stages", "head"})
_METADATA_REQUIRED_KEYS = frozenset({"in_channels", "num_classes", "hidden_dim", "mode"})
_METADATA_ALLOWED_KEYS = frozenset(
    {
        "in_channels",
        "num_classes",
        "hidden_dim",
        "mode",
        "source_checkpoint_path",
        "source_checkpoint_sha256",
    }
)
_STEM_KEYS = frozenset({"weight", "bias"})
_BLOCK_KEYS = frozenset({"in_channels", "out_channels", "stride", "conv1", "conv2", "downsample"})
_CONV_KEYS = frozenset({"w_packed", "rsign_beta", "alpha", "bn_scale", "bn_bias"})
_DOWNSAMPLE_KEYS = frozenset({"pool_stride", "weight", "bias"})
_HEAD_KEYS = frozenset({"fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias"})

# Expected CIFAR-ResNet-18 block topology: (in_channels, out_channels, stride, has_downsample).
_EXPECTED_STAGE_TOPOLOGY: tuple[tuple[tuple[int, int, int, bool], ...], ...] = (
    ((64, 64, 1, False), (64, 64, 1, False)),
    ((64, 128, 2, True), (128, 128, 1, False)),
    ((128, 256, 2, True), (256, 256, 1, False)),
    ((256, 512, 2, True), (512, 512, 1, False)),
)


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_path(path: str | Path) -> Path:
    return Path(path).resolve(strict=False)


def paths_refer_to_same_file(path_a: str | Path, path_b: str | Path) -> bool:
    """Return True if two paths resolve to the same target or same inode (including case-insensitive FS)."""
    a = Path(path_a)
    b = Path(path_b)
    if _resolve_path(a) == _resolve_path(b):
        return True
    if a.exists() and b.exists():
        try:
            return a.samefile(b)
        except OSError:
            return False
    return False


def atomic_write_file(
    dest: str | Path,
    write_fn: Callable[[Path], None],
    *,
    overwrite: bool = False,
    forbidden_inputs: Iterable[str | Path] = (),
) -> Path:
    """Atomically write ``dest`` via a unique temporary file in the same directory.

    Refuses to write over any path in ``forbidden_inputs`` even when
    ``overwrite=True``. When ``overwrite=False``, publishes with ``os.link`` +
    ``os.unlink`` so concurrent creation cannot silently clobber an existing file.
    """
    dest_path = Path(dest)
    for forbidden in forbidden_inputs:
        if paths_refer_to_same_file(dest_path, forbidden):
            raise ValueError(f"refusing to overwrite protected file: {dest_path}")

    if not overwrite and dest_path.exists():
        raise FileExistsError(
            f"output file already exists: {dest_path} (pass overwrite=True / --overwrite to replace)"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)

        write_fn(tmp_path)

        if overwrite:
            os.replace(tmp_path, dest_path)
            tmp_path = None
        else:
            os.link(tmp_path, dest_path)
            tmp_path.unlink()
            tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return dest_path


def _to_finite_fp16(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Convert a tensor to contiguous CPU float16 and reject any NaN or Inf values."""
    src = tensor.detach()
    if not torch.isfinite(src).all():
        bad = torch.nonzero(~torch.isfinite(src), as_tuple=False)
        raise ValueError(
            f"non-finite source values in {name} "
            f"(first bad index {bad[0].tolist()}, count={bad.shape[0]})"
        )
    fp16 = src.to(dtype=torch.float16).cpu().contiguous()
    if not torch.isfinite(fp16).all():
        bad = torch.nonzero(~torch.isfinite(fp16), as_tuple=False)
        raise ValueError(
            f"float16 overflow/non-finite values in {name} "
            f"(first bad index {bad[0].tolist()}, count={bad.shape[0]})"
        )
    return fp16


def _extract_bn_affine(bn: nn.BatchNorm2d, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute equivalent ``y = x * scale + bias`` BatchNorm parameters without mutating mode."""
    if bn.running_mean is None or bn.running_var is None:
        raise ValueError(f"{name}: BatchNorm2d must track running statistics for inference export")
    running_mean = bn.running_mean.detach().to(torch.float64)
    running_var = bn.running_var.detach().to(torch.float64)
    denom_arg = running_var + float(bn.eps)
    if not torch.isfinite(denom_arg).all() or not (denom_arg > 0).all():
        bad = torch.nonzero((~torch.isfinite(denom_arg)) | (denom_arg <= 0), as_tuple=False)
        raise ValueError(
            f"{name}: invalid running_var + eps at channel {bad[0].tolist()} "
            f"(count={bad.shape[0]})"
        )
    weight = (
        bn.weight.detach().to(torch.float64)
        if bn.weight is not None
        else torch.ones_like(running_mean)
    )
    bias = (
        bn.bias.detach().to(torch.float64)
        if bn.bias is not None
        else torch.zeros_like(running_mean)
    )
    scale = weight / torch.sqrt(denom_arg)
    shift = bias - running_mean * scale
    return scale, shift


def _fold_conv_bn(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold an eval-mode ``BatchNorm2d`` into a preceding ``Conv2d`` and validate float16."""
    scale_f64, shift_f64 = _extract_bn_affine(bn, f"{name}.bn")
    weight_f64 = conv.weight.detach().to(torch.float64)
    w_fused = _to_finite_fp16(weight_f64 * scale_f64.view(-1, 1, 1, 1), f"{name}.weight")
    if conv.bias is not None:
        b_raw = conv.bias.detach().to(torch.float64) * scale_f64 + shift_f64
    else:
        b_raw = shift_f64
    b_fused = _to_finite_fp16(b_raw, f"{name}.bias")
    return w_fused, b_fused


def _pack_binary_conv_bn(
    conv: BinaryConv2d,
    bn: nn.BatchNorm2d,
    name: str,
) -> dict[str, torch.Tensor]:
    exported = conv.export_binary_params()
    w_packed = pack_binary_weights(exported["w_bits"]).cpu().contiguous()
    bn_scale_f64, bn_bias_f64 = _extract_bn_affine(bn, f"{name}.bn")
    return {
        "w_packed": w_packed,
        "rsign_beta": _to_finite_fp16(exported["rsign_beta"], f"{name}.rsign_beta"),
        "alpha": _to_finite_fp16(exported["alpha"], f"{name}.alpha"),
        "bn_scale": _to_finite_fp16(bn_scale_f64, f"{name}.bn_scale"),
        "bn_bias": _to_finite_fp16(bn_bias_f64, f"{name}.bn_bias"),
    }


def _build_qat_model_from_raw(
    raw: Any,
    source_label: str,
    *,
    mode: str | None = None,
) -> tuple[BinaryCIFARResNet18, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise TypeError(
            f"unsupported checkpoint object type {type(raw).__name__} in {source_label}"
        )

    if "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError(f"model_state_dict must be a dict in {source_label}")
        metadata = raw.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError(f"checkpoint metadata must be a dict in {source_label}")
        raw_dict: dict[str, Any] = raw
    else:
        state_dict = raw
        metadata = {}
        raw_dict = {"model_state_dict": state_dict}

    for key, tensor in state_dict.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"invalid state_dict entry ({key!r}: {type(tensor).__name__}) in {source_label}"
            )

    for req_key, req_ndim in (
        ("conv1.weight", 4),
        ("head.fc1.weight", 2),
        ("head.fc2.weight", 2),
    ):
        if req_key not in state_dict:
            raise KeyError(f"missing required tensor {req_key!r} in {source_label}")
        if state_dict[req_key].ndim != req_ndim:
            raise ValueError(
                f"tensor {req_key!r} must be {req_ndim}D, got shape "
                f"{tuple(state_dict[req_key].shape)} in {source_label}"
            )

    in_channels = int(state_dict["conv1.weight"].shape[1])
    hidden_dim = int(state_dict["head.fc1.weight"].shape[0])
    num_classes = int(state_dict["head.fc2.weight"].shape[0])

    if mode is not None:
        resolved_mode = mode
    elif "mode" in metadata and metadata["mode"] is not None:
        resolved_mode = str(metadata["mode"])
    else:
        resolved_mode = "trained"

    if resolved_mode not in BINARY_MODES:
        raise ValueError(
            f"unknown binary mode {resolved_mode!r} in {source_label}; "
            f"expected one of {BINARY_MODES}"
        )

    model = BinaryCIFARResNet18(
        in_channels=in_channels,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        mode=resolved_mode,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, raw_dict


def load_qat_checkpoint_snapshot(
    checkpoint_path: str | Path,
    *,
    mode: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[BinaryCIFARResNet18, dict[str, Any], str, int]:
    """Read a QAT checkpoint file once, hash its bytes, and load safely with ``weights_only=True``.

    Returns:
        ``(model, raw_checkpoint_dict, sha256_hex, size_bytes)``.
    """
    ckpt_path = Path(checkpoint_path)
    raw_bytes = ckpt_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    size_bytes = len(raw_bytes)
    raw = torch.load(io.BytesIO(raw_bytes), map_location=map_location, weights_only=True)
    model, raw_dict = _build_qat_model_from_raw(raw, str(ckpt_path), mode=mode)
    return model, raw_dict, sha256_hex, size_bytes


def load_qat_model_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    mode: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[BinaryCIFARResNet18, dict[str, Any]]:
    """Load a ``BinaryCIFARResNet18`` checkpoint safely with ``weights_only=True``."""
    model, raw_dict, _, _ = load_qat_checkpoint_snapshot(
        checkpoint_path,
        mode=mode,
        map_location=map_location,
    )
    return model, raw_dict


def pack_binary_resnet18(
    model: BinaryCIFARResNet18,
    *,
    source_checkpoint_path: str | Path | None = None,
    source_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Convert a ``BinaryCIFARResNet18`` into a compact packed dictionary without mutating it.

    The resulting dictionary contains only ``uint32`` bit-packed weights for the
    16 hidden 3x3 binary convolutions and ``float16`` tensors for all remaining
    parameters, with no FP32 shadow weights.
    """
    stem_w, stem_b = _fold_conv_bn(model.conv1, model.bn1, "stem")

    stages: list[list[dict[str, Any]]] = []
    for stage_idx, stage in enumerate((model.layer1, model.layer2, model.layer3, model.layer4), 1):
        stage_blocks: list[dict[str, Any]] = []
        for block_idx, block in enumerate(stage):
            if not isinstance(block, BiRealBasicBlock):
                raise TypeError(f"expected BiRealBasicBlock, got {type(block).__name__}")
            block_prefix = f"layer{stage_idx}.{block_idx}"
            ds_payload: dict[str, Any] | None = None
            if block.downsample is not None:
                ds_layers = list(block.downsample)
                if len(ds_layers) == 3 and isinstance(ds_layers[0], nn.AvgPool2d):
                    pool_stride = (
                        ds_layers[0].stride
                        if isinstance(ds_layers[0].stride, int)
                        else int(ds_layers[0].stride[0])
                    )
                    ds_conv = ds_layers[1]
                    ds_bn = ds_layers[2]
                elif len(ds_layers) == 2:
                    pool_stride = 1
                    ds_conv = ds_layers[0]
                    ds_bn = ds_layers[1]
                else:
                    raise ValueError(f"unsupported downsample structure: {block.downsample}")
                if not isinstance(ds_conv, nn.Conv2d) or not isinstance(ds_bn, nn.BatchNorm2d):
                    raise TypeError("downsample must contain Conv2d followed by BatchNorm2d")
                ds_w, ds_b = _fold_conv_bn(ds_conv, ds_bn, f"{block_prefix}.downsample")
                ds_payload = {
                    "pool_stride": int(pool_stride),
                    "weight": ds_w,
                    "bias": ds_b,
                }

            stage_blocks.append(
                {
                    "in_channels": int(block.conv1.in_channels),
                    "out_channels": int(block.conv1.out_channels),
                    "stride": int(block.conv1.stride),
                    "conv1": _pack_binary_conv_bn(block.conv1, block.bn1, f"{block_prefix}.conv1"),
                    "conv2": _pack_binary_conv_bn(block.conv2, block.bn2, f"{block_prefix}.conv2"),
                    "downsample": ds_payload,
                }
            )
        stages.append(stage_blocks)

    head_payload = {
        "fc1_weight": _to_finite_fp16(model.head.fc1.weight, "head.fc1.weight"),
        "fc1_bias": _to_finite_fp16(model.head.fc1.bias, "head.fc1.bias"),
        "fc2_weight": _to_finite_fp16(model.head.fc2.weight, "head.fc2.weight"),
        "fc2_bias": _to_finite_fp16(model.head.fc2.bias, "head.fc2.bias"),
    }

    packed = {
        "format_version": PACKED_CHECKPOINT_VERSION,
        "metadata": {
            "in_channels": int(model.in_channels),
            "num_classes": int(model.num_classes),
            "hidden_dim": int(model.hidden_dim),
            "mode": str(model.mode),
            "source_checkpoint_path": (
                str(source_checkpoint_path) if source_checkpoint_path is not None else None
            ),
            "source_checkpoint_sha256": source_checkpoint_sha256,
        },
        "stem": {
            "weight": stem_w,
            "bias": stem_b,
        },
        "stages": stages,
        "head": head_payload,
    }
    validate_packed_checkpoint(packed)
    return packed


def _validate_tensor(
    obj: Any,
    name: str,
    expected_dtype: torch.dtype,
    expected_shape: tuple[int, ...],
    *,
    check_finite: bool = False,
) -> torch.Tensor:
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(obj).__name__}")
    if obj.dtype != expected_dtype:
        raise TypeError(f"{name} must have dtype {expected_dtype}, got {obj.dtype}")
    if tuple(obj.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(obj.shape)}")
    if check_finite and not torch.isfinite(obj).all():
        raise ValueError(f"{name} contains non-finite values")
    return obj


def _validate_dict_keys(
    mapping: dict[str, Any],
    *,
    required: frozenset[str],
    allowed: frozenset[str] | None = None,
    name: str,
) -> None:
    allowed_set = required if allowed is None else allowed
    keys = set(mapping.keys())
    missing = sorted(required - keys)
    if missing:
        raise KeyError(f"{name} missing required key(s): {missing}")
    extra = sorted(keys - allowed_set)
    if extra:
        raise ValueError(f"{name} contains unexpected key(s): {extra}")


def validate_packed_checkpoint(packed_ckpt: dict[str, Any]) -> None:
    """Strictly validate schema, key allowlists, dtypes, shapes, and topology."""
    if not isinstance(packed_ckpt, dict):
        raise TypeError(f"packed checkpoint must be a dict, got {type(packed_ckpt).__name__}")
    _validate_dict_keys(packed_ckpt, required=_TOP_LEVEL_KEYS, name="packed checkpoint")

    version = packed_ckpt["format_version"]
    if not _is_plain_int(version) or version != PACKED_CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported packed checkpoint version {version!r}; "
            f"expected {PACKED_CHECKPOINT_VERSION}"
        )

    meta = packed_ckpt["metadata"]
    if not isinstance(meta, dict):
        raise TypeError("packed checkpoint metadata must be a dict")
    _validate_dict_keys(
        meta,
        required=_METADATA_REQUIRED_KEYS,
        allowed=_METADATA_ALLOWED_KEYS,
        name="metadata",
    )
    in_channels = meta["in_channels"]
    num_classes = meta["num_classes"]
    hidden_dim = meta["hidden_dim"]
    mode = meta["mode"]
    if not _is_plain_int(in_channels) or in_channels <= 0:
        raise ValueError(f"invalid metadata.in_channels: {in_channels!r}")
    if not _is_plain_int(num_classes) or num_classes <= 0:
        raise ValueError(f"invalid metadata.num_classes: {num_classes!r}")
    if not _is_plain_int(hidden_dim) or hidden_dim <= 0:
        raise ValueError(f"invalid metadata.hidden_dim: {hidden_dim!r}")
    if not isinstance(mode, str) or mode not in BINARY_MODES:
        raise ValueError(f"invalid metadata.mode: {mode!r}; expected one of {BINARY_MODES}")
    for opt_str_key in ("source_checkpoint_path", "source_checkpoint_sha256"):
        if opt_str_key in meta and meta[opt_str_key] is not None and not isinstance(meta[opt_str_key], str):
            raise TypeError(f"metadata.{opt_str_key} must be str or None")

    stem = packed_ckpt["stem"]
    if not isinstance(stem, dict):
        raise TypeError("packed checkpoint stem must be a dict")
    _validate_dict_keys(stem, required=_STEM_KEYS, name="stem")
    _validate_tensor(
        stem["weight"],
        "stem.weight",
        torch.float16,
        (64, in_channels, 3, 3),
        check_finite=True,
    )
    _validate_tensor(
        stem["bias"],
        "stem.bias",
        torch.float16,
        (64,),
        check_finite=True,
    )

    stages = packed_ckpt["stages"]
    if not isinstance(stages, list) or len(stages) != len(_EXPECTED_STAGE_TOPOLOGY):
        raise ValueError(
            f"packed checkpoint must contain {len(_EXPECTED_STAGE_TOPOLOGY)} stages, "
            f"got {type(stages).__name__} of len {len(stages) if isinstance(stages, list) else 'n/a'}"
        )

    for stage_idx, (stage_blocks, expected_blocks) in enumerate(
        zip(stages, _EXPECTED_STAGE_TOPOLOGY, strict=True), 1
    ):
        if not isinstance(stage_blocks, list) or len(stage_blocks) != len(expected_blocks):
            raise ValueError(
                f"layer{stage_idx} must contain {len(expected_blocks)} blocks, "
                f"got {len(stage_blocks) if isinstance(stage_blocks, list) else type(stage_blocks).__name__}"
            )
        for block_idx, (block, (exp_in, exp_out, exp_stride, exp_has_ds)) in enumerate(
            zip(stage_blocks, expected_blocks, strict=True)
        ):
            prefix = f"layer{stage_idx}.{block_idx}"
            if not isinstance(block, dict):
                raise TypeError(f"{prefix} must be a dict")
            _validate_dict_keys(block, required=_BLOCK_KEYS, name=prefix)
            if block["in_channels"] != exp_in or not _is_plain_int(block["in_channels"]):
                raise ValueError(
                    f"{prefix}.in_channels={block['in_channels']!r}, expected {exp_in}"
                )
            if block["out_channels"] != exp_out or not _is_plain_int(block["out_channels"]):
                raise ValueError(
                    f"{prefix}.out_channels={block['out_channels']!r}, expected {exp_out}"
                )
            if block["stride"] != exp_stride or not _is_plain_int(block["stride"]):
                raise ValueError(f"{prefix}.stride={block['stride']!r}, expected {exp_stride}")

            for conv_name, c_in, c_out in (
                ("conv1", exp_in, exp_out),
                ("conv2", exp_out, exp_out),
            ):
                conv_cfg = block[conv_name]
                if not isinstance(conv_cfg, dict):
                    raise TypeError(f"{prefix}.{conv_name} must be a dict")
                _validate_dict_keys(conv_cfg, required=_CONV_KEYS, name=f"{prefix}.{conv_name}")
                _validate_tensor(
                    conv_cfg["w_packed"],
                    f"{prefix}.{conv_name}.w_packed",
                    torch.uint32,
                    (c_out, (c_in * 9) // 32),
                )
                _validate_tensor(
                    conv_cfg["rsign_beta"],
                    f"{prefix}.{conv_name}.rsign_beta",
                    torch.float16,
                    (c_in,),
                    check_finite=True,
                )
                for vec_name in ("alpha", "bn_scale", "bn_bias"):
                    _validate_tensor(
                        conv_cfg[vec_name],
                        f"{prefix}.{conv_name}.{vec_name}",
                        torch.float16,
                        (c_out,),
                        check_finite=True,
                    )

            ds_cfg = block["downsample"]
            if exp_has_ds:
                if not isinstance(ds_cfg, dict):
                    raise ValueError(f"{prefix}.downsample is required for this stage transition")
                _validate_dict_keys(
                    ds_cfg,
                    required=_DOWNSAMPLE_KEYS,
                    name=f"{prefix}.downsample",
                )
                pool_stride = ds_cfg["pool_stride"]
                if not _is_plain_int(pool_stride) or pool_stride != exp_stride:
                    raise ValueError(
                        f"{prefix}.downsample.pool_stride={pool_stride!r}, expected {exp_stride}"
                    )
                _validate_tensor(
                    ds_cfg["weight"],
                    f"{prefix}.downsample.weight",
                    torch.float16,
                    (exp_out, exp_in, 1, 1),
                    check_finite=True,
                )
                _validate_tensor(
                    ds_cfg["bias"],
                    f"{prefix}.downsample.bias",
                    torch.float16,
                    (exp_out,),
                    check_finite=True,
                )
            elif ds_cfg is not None:
                raise ValueError(f"{prefix}.downsample must be None for identity blocks")

    head = packed_ckpt["head"]
    if not isinstance(head, dict):
        raise TypeError("packed checkpoint head must be a dict")
    _validate_dict_keys(head, required=_HEAD_KEYS, name="head")
    _validate_tensor(
        head["fc1_weight"],
        "head.fc1_weight",
        torch.float16,
        (hidden_dim, 512),
        check_finite=True,
    )
    _validate_tensor(
        head["fc1_bias"],
        "head.fc1_bias",
        torch.float16,
        (hidden_dim,),
        check_finite=True,
    )
    _validate_tensor(
        head["fc2_weight"],
        "head.fc2_weight",
        torch.float16,
        (num_classes, hidden_dim),
        check_finite=True,
    )
    _validate_tensor(
        head["fc2_bias"],
        "head.fc2_bias",
        torch.float16,
        (num_classes,),
        check_finite=True,
    )


def _iter_packed_tensors(obj: Any) -> list[tuple[str, torch.Tensor]]:
    found: list[tuple[str, torch.Tensor]] = []

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, torch.Tensor):
            found.append((prefix, node))
        elif isinstance(node, dict):
            for key, value in node.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                _walk(value, next_prefix)
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                _walk(value, f"{prefix}[{idx}]")

    _walk(obj, "")
    return found


def compute_packed_size_stats(
    packed_ckpt: dict[str, Any],
    *,
    qat_model: BinaryCIFARResNet18 | None = None,
    qat_checkpoint_bytes: int | None = None,
    packed_checkpoint_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute actual tensor/file byte breakdown and compression ratios."""
    binary_conv_packed_bytes = 0
    fp16_other_bytes = 0
    num_binary_layers = 0

    for name, tensor in _iter_packed_tensors(packed_ckpt):
        nbytes = tensor.numel() * tensor.element_size()
        if name.endswith(".w_packed"):
            binary_conv_packed_bytes += nbytes
            num_binary_layers += 1
        else:
            fp16_other_bytes += nbytes

    total_model_packed_bytes = binary_conv_packed_bytes + fp16_other_bytes

    if qat_model is not None:
        measured_qat_fp32_bytes: int | None = sum(
            tensor.numel() * tensor.element_size() for tensor in qat_model.state_dict().values()
        )
        qat_binary_conv_bytes = sum(
            conv.weight.numel() * conv.weight.element_size()
            for conv in qat_model.binary_conv_layers()
        )
        estimated_qat_fp32_bytes: int | None = None
    else:
        measured_qat_fp32_bytes = None
        qat_binary_conv_bytes = None
        estimated_qat_fp32_bytes = binary_conv_packed_bytes * 32 + 2 * fp16_other_bytes

    binary_conv_fp32_bytes = (
        qat_binary_conv_bytes if qat_binary_conv_bytes is not None else binary_conv_packed_bytes * 32
    )
    total_model_fp32_bytes = (
        measured_qat_fp32_bytes
        if measured_qat_fp32_bytes is not None
        else int(estimated_qat_fp32_bytes or 0)
    )

    stats: dict[str, Any] = {
        "num_binary_layers": num_binary_layers,
        "binary_conv_fp32_bytes": binary_conv_fp32_bytes,
        "binary_conv_packed_bytes": binary_conv_packed_bytes,
        "binary_conv_compression_ratio": (
            binary_conv_fp32_bytes / binary_conv_packed_bytes if binary_conv_packed_bytes else 0.0
        ),
        "theoretical_binary_conv_compression_ratio": 32.0,
        "fp16_other_bytes": fp16_other_bytes,
        "measured_qat_fp32_bytes": measured_qat_fp32_bytes,
        "estimated_qat_fp32_bytes": estimated_qat_fp32_bytes,
        "qat_state_dict_bytes": measured_qat_fp32_bytes,
        "total_model_fp32_bytes": total_model_fp32_bytes,
        "total_model_packed_bytes": total_model_packed_bytes,
        "model_tensor_compression_ratio": (
            total_model_fp32_bytes / total_model_packed_bytes if total_model_packed_bytes else 0.0
        ),
        "qat_checkpoint_bytes": qat_checkpoint_bytes,
        "packed_checkpoint_bytes": packed_checkpoint_bytes,
        "file_compression_ratio": (
            qat_checkpoint_bytes / packed_checkpoint_bytes
            if qat_checkpoint_bytes and packed_checkpoint_bytes
            else None
        ),
    }
    return stats


def export_binary_checkpoint(
    qat_model_or_ckpt: BinaryCIFARResNet18 | str | Path,
    output_path: str | Path,
    *,
    mode: str | None = None,
    overwrite: bool = False,
    source_checkpoint_path: str | Path | None = None,
    source_checkpoint_sha256: str | None = None,
    qat_checkpoint_bytes: int | None = None,
    forbidden_inputs: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Export a ``BinaryCIFARResNet18`` model or QAT checkpoint file to packed format."""
    out_path = Path(output_path)
    all_forbidden: list[str | Path] = list(forbidden_inputs)

    if isinstance(qat_model_or_ckpt, (str, Path)):
        src_path = Path(qat_model_or_ckpt)
        all_forbidden.append(src_path)
        if paths_refer_to_same_file(out_path, src_path):
            raise ValueError(f"refusing to overwrite input checkpoint: {out_path}")
        if not overwrite and out_path.exists():
            raise FileExistsError(
                f"packed checkpoint already exists: {out_path} (pass overwrite=True to replace)"
            )
        model, _, sha256_hex, num_bytes = load_qat_checkpoint_snapshot(
            src_path,
            mode=mode,
            map_location="cpu",
        )
        source_path: Path | None = src_path
        source_sha256: str | None = sha256_hex
        qat_bytes: int | None = num_bytes
    elif isinstance(qat_model_or_ckpt, BinaryCIFARResNet18):
        model = qat_model_or_ckpt
        source_path = Path(source_checkpoint_path) if source_checkpoint_path is not None else None
        if source_path is not None:
            all_forbidden.append(source_path)
        source_sha256 = source_checkpoint_sha256
        qat_bytes = qat_checkpoint_bytes
    else:
        raise TypeError(
            "qat_model_or_ckpt must be a BinaryCIFARResNet18 or path to a checkpoint file"
        )

    packed = pack_binary_resnet18(
        model,
        source_checkpoint_path=source_path,
        source_checkpoint_sha256=source_sha256,
    )

    packed_bytes_box: list[int] = []
    packed_sha_box: list[str] = []

    def _write_packed(tmp: Path) -> None:
        torch.save(packed, tmp)
        packed_bytes_box.append(tmp.stat().st_size)
        packed_sha_box.append(hashlib.sha256(tmp.read_bytes()).hexdigest())

    atomic_write_file(
        out_path,
        _write_packed,
        overwrite=overwrite,
        forbidden_inputs=all_forbidden,
    )

    packed_bytes = packed_bytes_box[0]
    packed_sha256 = packed_sha_box[0]
    size_stats = compute_packed_size_stats(
        packed,
        qat_model=model,
        qat_checkpoint_bytes=qat_bytes,
        packed_checkpoint_bytes=packed_bytes,
    )
    return {
        "output_path": str(out_path),
        "packed_checkpoint_sha256": packed_sha256,
        "metadata": packed["metadata"],
        "size_stats": size_stats,
        "packed_checkpoint": packed,
    }


class TritonBinaryConvBNBlock(nn.Module):
    """Packed W1A1 3x3 binary convolution with fused alpha, BatchNorm, and residual add."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        w_packed: torch.Tensor,
        rsign_beta: torch.Tensor,
        alpha: torch.Tensor,
        bn_scale: torch.Tensor,
        bn_bias: torch.Tensor,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding

        if w_packed.dtype != torch.uint32:
            raise TypeError(f"w_packed must be torch.uint32, got {w_packed.dtype}")
        for buf_name, buf in (
            ("rsign_beta", rsign_beta),
            ("alpha", alpha),
            ("bn_scale", bn_scale),
            ("bn_bias", bn_bias),
        ):
            if buf.dtype != torch.float16:
                raise TypeError(f"{buf_name} must be torch.float16, got {buf.dtype}")

        self.register_buffer("w_packed", w_packed.contiguous().clone())
        self.register_buffer("rsign_beta", rsign_beta.contiguous().clone())
        self.register_buffer("alpha", alpha.contiguous().clone())
        self.register_buffer("bn_scale", bn_scale.contiguous().clone())
        self.register_buffer("bn_bias", bn_bias.contiguous().clone())

        # Non-persistent runtime buffers derived from persistent buffers.
        self.register_buffer("_w_packed_t", self.w_packed.t().contiguous(), persistent=False)
        self.register_buffer(
            "_eff_scale",
            (self.alpha.float() * self.bn_scale.float()).contiguous(),
            persistent=False,
        )
        self.register_buffer("_eff_bias", self.bn_bias.float().contiguous(), persistent=False)

        self.register_load_state_dict_post_hook(TritonBinaryConvBNBlock._on_load_state_dict)

    def refresh_runtime_buffers(self) -> None:
        """Recompute transposed weight view and float32 epilogue factors from persistent buffers."""
        self._w_packed_t = self.w_packed.t().contiguous()
        self._eff_scale = (self.alpha.float() * self.bn_scale.float()).contiguous()
        self._eff_bias = self.bn_bias.float().contiguous()

    @staticmethod
    def _on_load_state_dict(module: nn.Module, incompatible_keys: Any) -> None:
        if isinstance(module, TritonBinaryConvBNBlock):
            module.refresh_runtime_buffers()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Any:
        super()._apply(fn, recurse=recurse)
        # Keep derived epilogue factors in float32 on the target device even after .half()/.to().
        self.refresh_runtime_buffers()
        return self

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return binary_conv2d_triton(
            x,
            self._w_packed_t.t(),
            self.rsign_beta,
            stride=self.stride,
            padding=self.padding,
            residual=residual,
            out_dtype=x.dtype,
            eff_scale=self._eff_scale,
            eff_bias=self._eff_bias,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size=3, "
            f"stride={self.stride}, padding={self.padding}"
        )


class TritonBiRealBasicBlock(nn.Module):
    """Triton W1A1 Bi-Real residual block with double FP16 real-valued shortcuts."""

    def __init__(self, block_cfg: dict[str, Any]) -> None:
        super().__init__()
        in_channels = int(block_cfg["in_channels"])
        out_channels = int(block_cfg["out_channels"])
        stride = int(block_cfg["stride"])

        c1 = block_cfg["conv1"]
        c2 = block_cfg["conv2"]

        self.conv1 = TritonBinaryConvBNBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            w_packed=c1["w_packed"],
            rsign_beta=c1["rsign_beta"],
            alpha=c1["alpha"],
            bn_scale=c1["bn_scale"],
            bn_bias=c1["bn_bias"],
            padding=1,
        )
        self.conv2 = TritonBinaryConvBNBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            stride=1,
            w_packed=c2["w_packed"],
            rsign_beta=c2["rsign_beta"],
            alpha=c2["alpha"],
            bn_scale=c2["bn_scale"],
            bn_bias=c2["bn_bias"],
            padding=1,
        )

        self.downsample_pool: nn.AvgPool2d | None = None
        self.downsample_conv: nn.Conv2d | None = None
        ds_cfg = block_cfg.get("downsample")
        if ds_cfg is not None:
            pool_stride = int(ds_cfg["pool_stride"])
            if pool_stride > 1:
                self.downsample_pool = nn.AvgPool2d(kernel_size=pool_stride, stride=pool_stride)
            ds_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=True)
            ds_conv = ds_conv.to(dtype=torch.float16)
            with torch.no_grad():
                ds_conv.weight.copy_(ds_cfg["weight"])
                ds_conv.bias.copy_(ds_cfg["bias"])
            ds_conv.requires_grad_(False)
            self.downsample_conv = ds_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample_conv is not None:
            shortcut = self.downsample_pool(x) if self.downsample_pool is not None else x
            shortcut = self.downsample_conv(shortcut)
        else:
            shortcut = x
        out = self.conv1(x, residual=shortcut)
        out = self.conv2(out, residual=out)
        return out


class TritonBinaryResNet18(nn.Module):
    """End-to-end W1A1 + FP16 CIFAR-ResNet-18 running hidden 3x3 layers via Triton."""

    def __init__(self, packed_ckpt: dict[str, Any]) -> None:
        super().__init__()
        validate_packed_checkpoint(packed_ckpt)

        meta = packed_ckpt["metadata"]
        self.in_channels = int(meta["in_channels"])
        self.num_classes = int(meta["num_classes"])
        self.hidden_dim = int(meta["hidden_dim"])
        self.mode = str(meta["mode"])

        stem_cfg = packed_ckpt["stem"]
        self.stem = nn.Conv2d(
            self.in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        ).to(dtype=torch.float16)
        with torch.no_grad():
            self.stem.weight.copy_(stem_cfg["weight"])
            self.stem.bias.copy_(stem_cfg["bias"])

        stages = packed_ckpt["stages"]
        self.layer1 = nn.Sequential(*(TritonBiRealBasicBlock(cfg) for cfg in stages[0]))
        self.layer2 = nn.Sequential(*(TritonBiRealBasicBlock(cfg) for cfg in stages[1]))
        self.layer3 = nn.Sequential(*(TritonBiRealBasicBlock(cfg) for cfg in stages[2]))
        self.layer4 = nn.Sequential(*(TritonBiRealBasicBlock(cfg) for cfg in stages[3]))

        self.final_relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        head_cfg = packed_ckpt["head"]
        self.head = MLPHead(512, self.hidden_dim, self.num_classes).to(dtype=torch.float16)
        with torch.no_grad():
            self.head.fc1.weight.copy_(head_cfg["fc1_weight"])
            self.head.fc1.bias.copy_(head_cfg["fc1_bias"])
            self.head.fc2.weight.copy_(head_cfg["fc2_weight"])
            self.head.fc2.bias.copy_(head_cfg["fc2_bias"])

        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_packed_state(
        cls,
        packed_ckpt: dict[str, Any],
        device: str | torch.device = "cuda",
    ) -> TritonBinaryResNet18:
        """Instantiate ``TritonBinaryResNet18`` directly from an in-memory packed dict."""
        model = cls(packed_ckpt)
        return model.to(device=torch.device(device)).eval()

    @classmethod
    def from_packed_checkpoint(
        cls,
        path_or_dict: str | Path | dict[str, Any],
        device: str | torch.device = "cuda",
    ) -> TritonBinaryResNet18:
        """Instantiate ``TritonBinaryResNet18`` from a saved packed file or dict."""
        if isinstance(path_or_dict, (str, Path)):
            packed = torch.load(path_or_dict, map_location="cpu", weights_only=True)
        elif isinstance(path_or_dict, dict):
            packed = path_or_dict
        else:
            raise TypeError(f"expected path or dict, got {type(path_or_dict).__name__}")
        return cls.from_packed_state(packed, device=device)

    @classmethod
    def from_qat_model(
        cls,
        model: BinaryCIFARResNet18,
        device: str | torch.device = "cuda",
    ) -> TritonBinaryResNet18:
        """Pack an in-memory ``BinaryCIFARResNet18`` and build a Triton inference model."""
        packed = pack_binary_resnet18(model)
        return cls.from_packed_state(packed, device=device)

    def binary_conv_blocks(self) -> list[TritonBinaryConvBNBlock]:
        """Return all 16 packed Triton binary convolution blocks in forward order."""
        return [
            module
            for layer in (self.layer1, self.layer2, self.layer3, self.layer4)
            for module in layer.modules()
            if isinstance(module, TritonBinaryConvBNBlock)
        ]

    def forward(
        self,
        x: torch.Tensor,
        *,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.float16:
            x = x.to(dtype=torch.float16)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.final_relu(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.head(x)
        if output_dtype is not None and logits.dtype != output_dtype:
            logits = logits.to(dtype=output_dtype)
        return logits


def _verify_model_fp32(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.is_floating_point() and param.dtype != torch.float32:
            raise ValueError(f"QAT model parameter {name!r} must be float32, got {param.dtype}")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() and buf.dtype != torch.float32:
            raise ValueError(f"QAT model buffer {name!r} must be float32, got {buf.dtype}")


def evaluate_triton_vs_qat(
    qat_model: BinaryCIFARResNet18,
    triton_model: TritonBinaryResNet18,
    loader: DataLoader,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Evaluate PyTorch QAT (strict FP32, no TF32) and Triton W1A1 (FP16) on the same loader."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError("evaluate_triton_vs_qat requires a CUDA device")

    _verify_model_fp32(qat_model)

    qat_prev_modes = {mod: mod.training for mod in qat_model.modules()}
    tri_prev_modes = {mod: mod.training for mod in triton_model.modules()}
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32

    criterion = nn.CrossEntropyLoss()

    qat_loss = 0.0
    qat_top1 = 0
    qat_top5 = 0

    tri_loss = 0.0
    tri_top1 = 0
    tri_top5 = 0

    agree_count = 0
    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    total_logit_elems = 0
    sum_cos_sim = 0.0
    num_samples = 0

    try:
        # Disable inference_mode while moving models so BatchNorm buffers never become
        # inference tensors even when the caller invokes this helper inside inference_mode().
        with torch.inference_mode(False):
            qat_model = qat_model.to(dev)
            triton_model = triton_model.to(dev)
        qat_model.eval()
        triton_model.eval()
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=False):
            for inputs, targets in loader:
                inputs_fp32 = inputs.to(device=dev, dtype=torch.float32, non_blocking=True)
                inputs_fp16 = inputs_fp32.to(dtype=torch.float16)
                targets = targets.to(device=dev, dtype=torch.long, non_blocking=True)

                logits_qat = qat_model(inputs_fp32)
                if logits_qat.dtype != torch.float32:
                    raise RuntimeError(
                        f"expected float32 logits from QAT model, got {logits_qat.dtype}"
                    )
                logits_tri = triton_model(inputs_fp16)

                if not torch.isfinite(logits_qat).all():
                    raise RuntimeError("QAT FP32 evaluation produced non-finite logits")
                if not torch.isfinite(logits_tri).all():
                    raise RuntimeError("Triton W1A1 evaluation produced non-finite logits")

                logits_tri_f32 = logits_tri.float()
                batch_size = targets.shape[0]
                k = min(5, logits_qat.shape[1])

                qat_preds = logits_qat.topk(k, dim=1).indices
                tri_preds = logits_tri_f32.topk(k, dim=1).indices
                qat_matches = qat_preds.eq(targets.unsqueeze(1))
                tri_matches = tri_preds.eq(targets.unsqueeze(1))

                qat_loss += criterion(logits_qat, targets).item() * batch_size
                qat_top1 += int(qat_matches[:, 0].sum().item())
                qat_top5 += int(qat_matches[:, :k].sum().item())

                tri_loss += criterion(logits_tri_f32, targets).item() * batch_size
                tri_top1 += int(tri_matches[:, 0].sum().item())
                tri_top5 += int(tri_matches[:, :k].sum().item())

                agree_count += int(qat_preds[:, 0].eq(tri_preds[:, 0]).sum().item())

                diff = (logits_tri_f32 - logits_qat).abs()
                batch_max = float(diff.max().item())
                max_abs_diff = max(max_abs_diff, batch_max)
                sum_abs_diff += float(diff.sum().item())
                total_logit_elems += diff.numel()
                sum_cos_sim += float(
                    F.cosine_similarity(logits_tri_f32, logits_qat, dim=1).sum().item()
                )
                num_samples += batch_size
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        for mod, was_training in qat_prev_modes.items():
            mod.train(was_training)
        for mod, was_training in tri_prev_modes.items():
            mod.train(was_training)

    if num_samples == 0:
        raise ValueError("evaluation loader produced no samples")

    qat_top1_pct = 100.0 * qat_top1 / num_samples
    qat_top5_pct = 100.0 * qat_top5 / num_samples
    tri_top1_pct = 100.0 * tri_top1 / num_samples
    tri_top5_pct = 100.0 * tri_top5 / num_samples

    return {
        "qat_fp32": {
            "loss": qat_loss / num_samples,
            "top1": qat_top1_pct,
            "top5": qat_top5_pct,
            "num_samples": num_samples,
        },
        "triton_w1a1": {
            "loss": tri_loss / num_samples,
            "top1": tri_top1_pct,
            "top5": tri_top5_pct,
            "num_samples": num_samples,
        },
        "top1_diff_pp": tri_top1_pct - qat_top1_pct,
        "top5_diff_pp": tri_top5_pct - qat_top5_pct,
        "prediction_agreement_pct": 100.0 * agree_count / num_samples,
        "max_logit_abs_diff": max_abs_diff,
        "mean_logit_abs_diff": sum_abs_diff / total_logit_elems,
        "mean_logit_cosine_sim": sum_cos_sim / num_samples,
    }
