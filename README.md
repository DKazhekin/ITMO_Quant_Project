# Binary Convolutional Networks (W1A1) and Triton Implicit-GEMM Inference

Experimental study of 1-bit weights and 1-bit activations (`W1A1`) convolutional neural networks (`CIFAR-ResNet-18` with `Bi-Real Net + RSign`) on image classification (`CIFAR-100`) and keyword spotting (`Google Speech Commands v2-12`), together with custom Triton `CONV -> implicit GEMM` inference kernels based on `uint32` bit-packing and `XOR + popcount`.

## Setup

Requires Python 3.11–3.12 and an NVIDIA GPU with CUDA 12.8 support:

```bash
uv sync --python 3.12
uv run pytest tests/test_env_smoke.py
```

## Structure

- `src/itmo_quant/data/` — dataset loading, preprocessing, and spectrogram caching (`CIFAR-100`, `Google Speech Commands v2-12`).
- `src/itmo_quant/models/` — full-precision and `W1A1` binary `CIFAR-ResNet-18` architectures with shared `MLP` classification head.
- `src/itmo_quant/train/` — QAT training, evaluation (`FP32`/`FP16`), and 1-bit PTQ baseline.
- `src/itmo_quant/triton_kernels/` — `uint32` bit-packing and Triton `CONV -> implicit GEMM` (`XOR + popcount`) inference kernels.
- `scripts/` — dataset analysis, training matrix, binary export, benchmarking, and plotting scripts.
- `tests/` — numerical equivalence and end-to-end verification tests.
- `docs/report.md` — full technical report.
