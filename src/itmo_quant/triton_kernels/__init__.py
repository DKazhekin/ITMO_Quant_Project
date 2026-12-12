"""Bit-packing utilities, Triton W1A1 implicit-GEMM kernels, and TritonBinaryResNet18."""

from .bin_conv_implicit_gemm import bin_conv_implicit_gemm, binary_conv2d_triton
from .bitpack import (
    pack_activations_ref,
    pack_activations_triton,
    pack_binary_weights,
    unpack_activations,
    unpack_binary_weights,
)
from .triton_resnet import (
    PACKED_CHECKPOINT_VERSION,
    TritonBinaryConvBNBlock,
    TritonBinaryResNet18,
    TritonBiRealBasicBlock,
    atomic_write_file,
    compute_packed_size_stats,
    evaluate_triton_vs_qat,
    export_binary_checkpoint,
    load_qat_checkpoint_snapshot,
    load_qat_model_from_checkpoint,
    pack_binary_resnet18,
    paths_refer_to_same_file,
    validate_packed_checkpoint,
)

__all__ = [
    "PACKED_CHECKPOINT_VERSION",
    "TritonBiRealBasicBlock",
    "TritonBinaryConvBNBlock",
    "TritonBinaryResNet18",
    "atomic_write_file",
    "bin_conv_implicit_gemm",
    "binary_conv2d_triton",
    "compute_packed_size_stats",
    "evaluate_triton_vs_qat",
    "export_binary_checkpoint",
    "load_qat_checkpoint_snapshot",
    "load_qat_model_from_checkpoint",
    "pack_activations_ref",
    "pack_activations_triton",
    "pack_binary_resnet18",
    "pack_binary_weights",
    "paths_refer_to_same_file",
    "unpack_activations",
    "unpack_binary_weights",
    "validate_packed_checkpoint",
]
