"""CIFAR-100 dataset loading with a deterministic, stratified train/validation split.

The official 50,000-image training set is split per class into a training and a
validation part (default: 50 validation images per class).  The official
10,000-image test set is used as-is and never participates in the split or in
any statistics computation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100

CIFAR100_MEAN: tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: tuple[float, float, float] = (0.2675, 0.2565, 0.2761)

NUM_CLASSES = 100
TRAIN_SAMPLES = 50_000
TEST_SAMPLES = 10_000

Transform = Callable[[Any], torch.Tensor]


def build_cifar100_transforms(train: bool) -> transforms.Compose:
    """Build the image transform pipeline.

    Training uses random crop and horizontal flip augmentation; validation and
    test use deterministic conversion and normalization only.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def stratified_split_indices(
    targets: Sequence[int] | np.ndarray,
    val_per_class: int,
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> tuple[list[int], list[int]]:
    """Split sample indices into train and validation parts, stratified by class.

    Every class contributes exactly ``val_per_class`` validation samples; the
    remaining samples form the training part.  The selection is deterministic
    for a fixed ``seed``.  Returned index lists are sorted.
    """
    if val_per_class < 1:
        raise ValueError(f"val_per_class must be at least 1, got {val_per_class}")

    targets_array = np.asarray(targets, dtype=np.int64)
    if targets_array.ndim != 1:
        raise ValueError("targets must be a one-dimensional sequence")

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for class_index in range(num_classes):
        class_indices = np.flatnonzero(targets_array == class_index)
        if class_indices.size <= val_per_class:
            raise ValueError(
                f"class {class_index} has {class_indices.size} samples, "
                f"cannot hold val_per_class={val_per_class}"
            )
        permutation = rng.permutation(class_indices)
        val_indices.extend(permutation[:val_per_class].tolist())
        train_indices.extend(permutation[val_per_class:].tolist())

    if len(train_indices) + len(val_indices) != targets_array.size:
        raise ValueError(
            "targets contain classes outside the expected range: "
            f"split covers {len(train_indices) + len(val_indices)} of "
            f"{targets_array.size} samples"
        )

    return sorted(train_indices), sorted(val_indices)


class _SubsetWithTransform(Dataset[tuple[torch.Tensor, int]]):
    """Subset view that applies its own transform to samples of a base dataset.

    A single base dataset (loaded without transform) can therefore serve both
    the training and the validation subsets without their transforms interfering.
    """

    def __init__(
        self,
        base: Dataset[tuple[Any, int]],
        indices: Sequence[int],
        transform: Transform,
    ) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.base[self.indices[index]]
        return self.transform(image), int(target)


def get_cifar100_datasets(
    data_dir: str | Path,
    val_per_class: int = 50,
    seed: int = 42,
    download: bool = True,
) -> tuple[Dataset[tuple[torch.Tensor, int]], Dataset[tuple[torch.Tensor, int]], Dataset]:
    """Load CIFAR-100 as ``(train, val, test)`` datasets.

    Train and validation are disjoint subsets of the official training set; the
    test dataset is the untouched official test set.
    """
    root = Path(data_dir)
    base = CIFAR100(root=str(root), train=True, transform=None, download=download)
    test_dataset = CIFAR100(
        root=str(root),
        train=False,
        transform=build_cifar100_transforms(train=False),
        download=download,
    )

    train_indices, val_indices = stratified_split_indices(base.targets, val_per_class, seed)
    train_dataset = _SubsetWithTransform(base, train_indices, build_cifar100_transforms(train=True))
    val_dataset = _SubsetWithTransform(base, val_indices, build_cifar100_transforms(train=False))
    return train_dataset, val_dataset, test_dataset


def get_cifar100_dataloaders(
    data_dir: str | Path,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    val_per_class: int = 50,
    seed: int = 42,
    download: bool = True,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build ``(train, val, test)`` data loaders for CIFAR-100."""
    train_dataset, val_dataset, test_dataset = get_cifar100_datasets(
        data_dir=data_dir,
        val_per_class=val_per_class,
        seed=seed,
        download=download,
    )
    generator = torch.Generator().manual_seed(seed)
    common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def _check_finite(dataset: Dataset, sample_limit: int = 256) -> dict[str, Any]:
    """Run a sample of the dataset through its transform and check finiteness."""
    step = max(1, len(dataset) // sample_limit)
    checked = 0
    nan_count = 0
    inf_count = 0
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    for index in range(0, len(dataset), step):
        image, _ = dataset[index]
        if shape is None:
            shape = tuple(image.shape)
            dtype = str(image.dtype).replace("torch.", "")
        elif tuple(image.shape) != shape:
            raise RuntimeError(f"inconsistent sample shape: {tuple(image.shape)} != {shape}")
        checked += 1
        nan_count += int(torch.isnan(image).sum())
        inf_count += int(torch.isinf(image).sum())
    if shape is None:
        raise RuntimeError("dataset is empty")
    return {
        "samples": checked,
        "shape": list(shape),
        "dtype": dtype,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def compute_cifar100_stats(
    data_dir: str | Path,
    val_per_class: int = 50,
    seed: int = 42,
    download: bool = True,
) -> dict[str, Any]:
    """Compute summary statistics for the CIFAR-100 split.

    Channel mean and standard deviation are measured on the training split in
    the ``[0, 1]`` pixel range, matching ``ToTensor`` preprocessing.
    """
    train_dataset, val_dataset, test_dataset = get_cifar100_datasets(
        data_dir=data_dir,
        val_per_class=val_per_class,
        seed=seed,
        download=download,
    )
    assert isinstance(train_dataset, _SubsetWithTransform)
    assert isinstance(val_dataset, _SubsetWithTransform)

    base = train_dataset.base
    targets = np.asarray(base.targets, dtype=np.int64)
    pixel_data = np.asarray(base.data)

    train_indices = np.asarray(train_dataset.indices, dtype=np.int64)
    val_indices = np.asarray(val_dataset.indices, dtype=np.int64)
    test_targets = np.asarray(test_dataset.targets, dtype=np.int64)

    class_counts = {
        "train": np.bincount(targets[train_indices], minlength=NUM_CLASSES).tolist(),
        "val": np.bincount(targets[val_indices], minlength=NUM_CLASSES).tolist(),
        "test": np.bincount(test_targets, minlength=NUM_CLASSES).tolist(),
    }
    split_sizes = {
        "train": int(train_indices.size),
        "val": int(val_indices.size),
        "test": int(test_targets.size),
    }

    if split_sizes["train"] + split_sizes["val"] != int(targets.size):
        raise RuntimeError("train and validation split sizes do not cover the training set")

    train_pixels = pixel_data[train_indices].astype(np.float32) / 255.0
    channel_mean = train_pixels.mean(axis=(0, 1, 2), dtype=np.float64)
    channel_std = np.sqrt(np.maximum(train_pixels.var(axis=(0, 1, 2), dtype=np.float64), 0.0))

    finite = _check_finite(train_dataset)
    if finite["nan_count"] or finite["inf_count"]:
        raise RuntimeError(f"CIFAR-100 samples contain non-finite values: {finite}")

    classes = list(getattr(base, "classes", [str(i) for i in range(NUM_CLASSES)]))

    return {
        "dataset": "cifar100",
        "num_classes": NUM_CLASSES,
        "classes": classes,
        "seed": seed,
        "val_per_class": val_per_class,
        "image_shape": finite["shape"],
        "image_dtype": finite["dtype"],
        "raw_image_dtype": str(pixel_data.dtype),
        "splits": {
            split: {
                "size": split_sizes[split],
                "class_counts": class_counts[split],
                "class_counts_min": int(min(class_counts[split])),
                "class_counts_max": int(max(class_counts[split])),
            }
            for split in ("train", "val", "test")
        },
        "channel_mean": [float(value) for value in channel_mean],
        "channel_std": [float(value) for value in channel_std],
        "normalize": {
            "mean": list(CIFAR100_MEAN),
            "std": list(CIFAR100_STD),
        },
        "finite_check": {
            "split": "train",
            "samples": finite["samples"],
            "nan_count": finite["nan_count"],
            "inf_count": finite["inf_count"],
        },
    }
