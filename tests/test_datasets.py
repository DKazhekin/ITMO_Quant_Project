"""Unit tests for the dataset pipelines.

Speech Commands tests build a small synthetic dataset tree so they never need
the real download; CIFAR-100 tests replace the torchvision dataset with a
lightweight in-memory stand-in.
"""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from itmo_quant.data import cifar100 as cifar100_module
from itmo_quant.data import speech_commands as speech_module
from itmo_quant.data.cifar100 import (
    CIFAR100_MEAN,
    CIFAR100_STD,
    compute_cifar100_stats,
    get_cifar100_dataloaders,
    get_cifar100_datasets,
    stratified_split_indices,
)
from itmo_quant.data.speech_commands import (
    CLASSES_12,
    CLIP_SAMPLES,
    MEL_FRAMES,
    N_MELS,
    SILENCE_INDEX,
    UNKNOWN_INDEX,
    SpecAugmentConfig,
    SpeechCommandsDataset,
    build_or_load_speech_commands_cache,
    compute_speech_commands_stats,
    ensure_speech_commands,
    get_speech_commands_dataloaders,
    get_speech_commands_datasets,
    load_clip,
    spec_augment,
)

UNKNOWN_WORDS = [f"word_{index:02d}" for index in range(25)]


# ---------------------------------------------------------------------------
# Synthetic Speech Commands tree
# ---------------------------------------------------------------------------


def _write_wav(
    path: Path,
    *,
    seconds: float = 0.6,
    sample_rate: int = 16_000,
    frequency: float = 440.0,
    channels: int = 1,
    amplitude: float = 0.4,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = round(seconds * sample_rate)
    time = np.arange(num_samples, dtype=np.float32) / sample_rate
    waveform = amplitude * np.sin(2.0 * np.pi * frequency * time)
    if channels > 1:
        waveform = np.stack(
            [waveform * (1.0 - 0.1 * channel) for channel in range(channels)], axis=1
        )
    sf.write(str(path), waveform.astype(np.float32), sample_rate, subtype="PCM_16")


def _make_speech_tree(data_dir: Path) -> Path:
    root = data_dir / "speech_commands_v0.02"
    root.mkdir(parents=True)
    validation: list[str] = []
    testing: list[str] = []

    for word_index, word in enumerate(speech_module.COMMANDS_10):
        for split, count in (("train", 6), ("val", 2), ("test", 2)):
            for index in range(count):
                relative = f"{word}/{word}_{split}_{index}.wav"
                options: dict[str, Any] = {"frequency": 300.0 + 40.0 * word_index}
                if word == "yes" and split == "train" and index == 0:
                    options["seconds"] = 2.0
                if word == "no" and split == "train" and index == 0:
                    options["sample_rate"] = 8_000
                if word == "up" and split == "train" and index == 0:
                    options["channels"] = 2
                _write_wav(root / relative, **options)
                if split == "val":
                    validation.append(relative)
                elif split == "test":
                    testing.append(relative)

    for word in UNKNOWN_WORDS:
        for split, count in (("train", 3), ("val", 1), ("test", 1)):
            for index in range(count):
                relative = f"{word}/{word}_{split}_{index}.wav"
                _write_wav(root / relative, frequency=600.0)
                if split == "val":
                    validation.append(relative)
                elif split == "test":
                    testing.append(relative)

    noise_dir = root / "_background_noise_"
    noise_dir.mkdir()
    generator = np.random.default_rng(1234)
    for name in ("noise_a.wav", "noise_b.wav"):
        waveform = 0.1 * generator.standard_normal(30 * 16_000).astype(np.float32)
        sf.write(str(noise_dir / name), waveform, 16_000, subtype="PCM_16")

    (root / "validation_list.txt").write_text("\n".join(validation) + "\n", encoding="utf-8")
    (root / "testing_list.txt").write_text("\n".join(testing) + "\n", encoding="utf-8")
    return data_dir


@pytest.fixture()
def speech_data_dir(tmp_path: Path) -> Path:
    return _make_speech_tree(tmp_path)


@pytest.fixture()
def speech_cache(speech_data_dir: Path) -> dict[str, Any]:
    return build_or_load_speech_commands_cache(speech_data_dir, download=False)


# ---------------------------------------------------------------------------
# Speech Commands preprocessing
# ---------------------------------------------------------------------------


def test_load_clip_handles_short_long_resampled_and_stereo(
    speech_data_dir: Path,
) -> None:
    root = speech_data_dir / "speech_commands_v0.02"
    short = load_clip(root / "yes" / "yes_train_1.wav")
    long = load_clip(root / "yes" / "yes_train_0.wav")
    downsampled = load_clip(root / "no" / "no_train_0.wav")
    stereo = load_clip(root / "up" / "up_train_0.wav")

    for waveform in (short, long, downsampled, stereo):
        assert waveform.shape == (CLIP_SAMPLES,)
        assert waveform.dtype == torch.float32
        assert torch.isfinite(waveform).all()
    # A 2-second clip is center-cropped, so its energy stays well above zero.
    assert long.abs().mean() > 0.05


def test_silence_segments_do_not_overlap_between_splits(speech_cache: dict[str, Any]) -> None:
    intervals: dict[str, list[tuple[str, int, int]]] = {}
    for split in ("train", "val", "test"):
        specs = speech_cache["silence_specs"][split]
        intervals[split] = [
            (spec["file"], spec["start"], spec["start"] + CLIP_SAMPLES) for spec in specs
        ]

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        for file_a, start_a, end_a in intervals[split_a]:
            for file_b, start_b, end_b in intervals[split_b]:
                if file_a != file_b:
                    continue
                assert end_a <= start_b or end_b <= start_a, (
                    f"{split_a} [{start_a}, {end_a}) overlaps "
                    f"{split_b} [{start_b}, {end_b}) in {file_a}"
                )


def test_silence_partition_matches_declared_fractions(speech_cache: dict[str, Any]) -> None:
    boundaries = {"train": (0.0, 0.75), "val": (0.75, 0.875), "test": (0.875, 1.0)}
    num_frames = 30 * 16_000
    for split, (low, high) in boundaries.items():
        for spec in speech_cache["silence_specs"][split]:
            assert spec["start"] >= round(low * num_frames)
            assert spec["start"] + CLIP_SAMPLES <= round(high * num_frames)


def test_silence_sampling_zero_ratio_and_gain_bounds() -> None:
    rng = np.random.default_rng(42)
    segments = [("noise.wav", 0, 60 * 16_000)]
    specs = speech_module._sample_silence_specs(segments, 1000, rng)
    gains = np.asarray([spec.gain for spec in specs])
    assert gains.min() >= 0.0
    assert gains.max() <= speech_module.SILENCE_GAIN_MAX
    zero_fraction = float((gains == 0.0).mean())
    assert 0.07 <= zero_fraction <= 0.13


def test_unknown_sampling_is_stratified_and_balanced() -> None:
    files_by_word = {
        "yes": ["yes/a.wav", "yes/b.wav"],
        **{word: [f"{word}/a.wav", f"{word}/b.wav"] for word in UNKNOWN_WORDS},
    }
    rng = np.random.default_rng(0)
    selected = speech_module._select_unknown_files(files_by_word, UNKNOWN_WORDS, 10, rng)
    assert len(selected) == 10
    per_word = np.bincount(
        [UNKNOWN_WORDS.index(relative.split("/")[0]) for relative in selected],
        minlength=len(UNKNOWN_WORDS),
    )
    assert per_word.max() - per_word.min() <= 1


def test_cache_split_sizes_and_class_balance(speech_cache: dict[str, Any]) -> None:
    assert speech_cache["split_sizes"] == {"train": 72, "val": 24, "test": 24}
    for split, expected_core in (("train", 6), ("val", 2), ("test", 2)):
        counts = speech_cache["class_counts"][split]
        assert counts[:10] == [expected_core] * 10
        assert counts[UNKNOWN_INDEX] == expected_core
        assert counts[SILENCE_INDEX] == expected_core
        assert speech_cache[f"{split}_y"].shape == (speech_cache["split_sizes"][split],)


def test_cache_tensor_shapes_and_dtypes(speech_cache: dict[str, Any]) -> None:
    for split in ("train", "val", "test"):
        features = speech_cache[f"{split}_x"]
        assert features.dtype == torch.float16
        assert tuple(features.shape[1:]) == (1, N_MELS, MEL_FRAMES)
        assert torch.isfinite(features).all()
        assert speech_cache[f"{split}_y"].dtype == torch.int64


def test_cache_roundtrip_reuses_file(speech_data_dir: Path) -> None:
    first = build_or_load_speech_commands_cache(speech_data_dir, download=False)
    cache_path = Path(first["cache_path"])
    assert cache_path.is_file()
    first_mtime = cache_path.stat().st_mtime_ns

    second = build_or_load_speech_commands_cache(speech_data_dir, download=False)
    assert cache_path.stat().st_mtime_ns == first_mtime
    for split in ("train", "val", "test"):
        assert torch.equal(first[f"{split}_x"], second[f"{split}_x"])
        assert torch.equal(first[f"{split}_y"], second[f"{split}_y"])
    assert second["norm_mean"] == first["norm_mean"]
    assert second["norm_std"] == first["norm_std"]

    build_or_load_speech_commands_cache(speech_data_dir, download=False, force_rebuild=True)
    assert cache_path.stat().st_mtime_ns != first_mtime


def test_cache_path_encodes_seed(speech_data_dir: Path) -> None:
    cache = build_or_load_speech_commands_cache(speech_data_dir, seed=7, download=False)
    assert Path(cache["cache_path"]).name == "speech_commands_v2_12_seed7_mel64x64.pt"


def test_normalization_uses_train_split_only(speech_data_dir: Path) -> None:
    first = build_or_load_speech_commands_cache(speech_data_dir, download=False)
    root = speech_data_dir / "speech_commands_v0.02"

    _write_wav(root / "yes" / "yes_val_0.wav", seconds=1.5, frequency=3000.0, amplitude=0.9)
    second = build_or_load_speech_commands_cache(
        speech_data_dir, download=False, force_rebuild=True
    )
    assert second["norm_mean"] == pytest.approx(first["norm_mean"], rel=1e-12, abs=1e-12)
    assert second["norm_std"] == pytest.approx(first["norm_std"], rel=1e-12, abs=1e-12)
    assert not torch.equal(first["val_x"], second["val_x"])

    _write_wav(root / "yes" / "yes_train_1.wav", seconds=0.6, frequency=1200.0)
    third = build_or_load_speech_commands_cache(speech_data_dir, download=False, force_rebuild=True)
    assert third["norm_mean"] != pytest.approx(first["norm_mean"], rel=1e-9, abs=1e-9)


def test_dataset_returns_float32_samples(speech_cache: dict[str, Any]) -> None:
    dataset = SpeechCommandsDataset(
        speech_cache["train_x"], speech_cache["train_y"], speech_cache["classes"]
    )
    sample, label = dataset[0]
    assert sample.shape == (1, N_MELS, MEL_FRAMES)
    assert sample.dtype == torch.float32
    assert torch.equal(sample, speech_cache["train_x"][0].to(torch.float32))
    assert isinstance(label, int)
    assert 0 <= label < len(CLASSES_12)


def test_spec_augment_preserves_shape_and_changes_values(speech_cache: dict[str, Any]) -> None:
    features = speech_cache["train_x"][:8].to(torch.float32)
    generator = torch.Generator().manual_seed(0)
    augmented = [spec_augment(features[0], SpecAugmentConfig(), generator) for _ in range(5)]
    for sample in augmented:
        assert sample.shape == (1, N_MELS, MEL_FRAMES)
        assert sample.dtype == torch.float32
        assert torch.isfinite(sample).all()
    assert any(not torch.equal(sample, features[0]) for sample in augmented)

    dataset = SpeechCommandsDataset(
        speech_cache["train_x"],
        speech_cache["train_y"],
        speech_cache["classes"],
        augment=True,
        generator=torch.Generator().manual_seed(1),
    )
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert first.shape == second.shape == (1, N_MELS, MEL_FRAMES)
    assert not torch.equal(first, second)


def test_dataloaders_shapes(speech_data_dir: Path) -> None:
    train_loader, val_loader, test_loader = get_speech_commands_dataloaders(
        speech_data_dir,
        batch_size=8,
        eval_batch_size=4,
        num_workers=0,
        download=False,
        pin_memory=False,
    )
    inputs, targets = next(iter(train_loader))
    assert inputs.shape == (8, 1, N_MELS, MEL_FRAMES)
    assert targets.shape == (8,)
    val_inputs, _ = next(iter(val_loader))
    assert val_inputs.shape == (4, 1, N_MELS, MEL_FRAMES)
    assert len(test_loader.dataset) == 24


def test_get_datasets_augments_train_only(speech_data_dir: Path) -> None:
    train_dataset, val_dataset, test_dataset = get_speech_commands_datasets(
        speech_data_dir, download=False
    )
    assert train_dataset.augment is True
    assert val_dataset.augment is False
    assert test_dataset.augment is False


def test_stats_cover_all_splits(speech_data_dir: Path) -> None:
    stats = compute_speech_commands_stats(speech_data_dir, download=False)
    assert stats["spectrogram_shape"] == [1, 64, 64]
    assert stats["dtype"] == "float16"
    assert stats["normalization"]["source_split"] == "train"
    assert abs(stats["normalization"]["train_normalized_mean"]) < 1e-2
    assert stats["normalization"]["train_normalized_std"] == pytest.approx(1.0, abs=1e-2)
    for split in ("train", "val", "test"):
        split_stats = stats["splits"][split]
        assert split_stats["nan_count"] == 0
        assert split_stats["inf_count"] == 0
        assert sum(split_stats["class_counts"]) == split_stats["size"]
    json.dumps(stats["config"])


def test_ensure_speech_commands_requires_download_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ensure_speech_commands(tmp_path / "missing", download=False)


def test_ensure_speech_commands_accepts_existing_tree(
    speech_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_download(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access is not expected")

    monkeypatch.setattr(speech_module, "_download", fail_download)
    root = ensure_speech_commands(speech_data_dir, download=True)
    assert root == speech_data_dir / "speech_commands_v0.02"
    assert (root / speech_module.EXTRACTION_MARKER).is_file()


def _build_archive(tmp_path: Path) -> Path:
    prepared = _make_speech_tree(tmp_path / "prepared")
    source_root = prepared / "speech_commands_v0.02"
    archive = tmp_path / "speech_commands_v0.02.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source_root, arcname="speech_commands_v0.02")
    return archive


def test_ensure_speech_commands_downloads_and_extracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _build_archive(tmp_path)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    root = speech_module._extract_archive(archive, extracted)
    assert root == extracted / "speech_commands_v0.02"
    assert speech_module._looks_extracted(root)

    def fake_download(url: str, destination: Path) -> None:
        assert url == speech_module.ARCHIVE_URL
        shutil.copy(archive, destination)

    monkeypatch.setattr(speech_module, "_download", fake_download)
    data_dir = tmp_path / "data"
    downloaded_root = ensure_speech_commands(data_dir, download=True, keep_archive=False)
    assert speech_module._looks_extracted(downloaded_root)
    assert (downloaded_root / speech_module.EXTRACTION_MARKER).is_file()
    assert not (data_dir / "speech_commands_v0.02.tar.gz").exists()
    assert not list(data_dir.glob("*.part"))


def test_segment_bounds_keep_splits_apart() -> None:
    num_frames = 30 * 16_000
    train = speech_module._segment_bounds(num_frames, "train")
    val = speech_module._segment_bounds(num_frames, "val")
    test = speech_module._segment_bounds(num_frames, "test")
    assert train is not None and val is not None and test is not None
    assert train[1] + CLIP_SAMPLES <= val[0]
    assert val[1] + CLIP_SAMPLES <= test[0]
    assert test[1] == num_frames
    assert speech_module._segment_bounds(4 * 16_000, "val") is None


# ---------------------------------------------------------------------------
# CIFAR-100
# ---------------------------------------------------------------------------

CIFAR_SAMPLES_PER_CLASS_TRAIN = 10
CIFAR_SAMPLES_PER_CLASS_TEST = 4


def _fake_cifar_data(samples_per_class: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    data = generator.integers(
        0,
        256,
        size=(100 * samples_per_class, 32, 32, 3),
        dtype=np.uint8,
    )
    return data


class FakeCIFAR100(torch.utils.data.Dataset):
    """Minimal torchvision-compatible CIFAR-100 stand-in."""

    instances: ClassVar[list[FakeCIFAR100]] = []

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Any = None,
        download: bool = False,
    ) -> None:
        del root, download
        self.train = train
        samples_per_class = CIFAR_SAMPLES_PER_CLASS_TRAIN if train else CIFAR_SAMPLES_PER_CLASS_TEST
        self.data = _fake_cifar_data(samples_per_class, seed=0 if train else 1)
        self.targets = [index // samples_per_class for index in range(len(self.data))]
        self.classes = [f"class_{index:03d}" for index in range(100)]
        self.transform = transform
        FakeCIFAR100.instances.append(self)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


@pytest.fixture()
def fake_cifar(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    FakeCIFAR100.instances = []
    monkeypatch.setattr(cifar100_module, "CIFAR100", FakeCIFAR100)
    return tmp_path


def test_stratified_split_is_balanced_and_disjoint() -> None:
    targets = np.repeat(np.arange(100), 10)
    train_indices, val_indices = stratified_split_indices(targets, val_per_class=3, seed=42)
    assert len(val_indices) == 300
    assert len(train_indices) == 700
    assert set(train_indices).isdisjoint(val_indices)
    assert sorted(train_indices + val_indices) == list(range(1000))
    val_targets = targets[val_indices]
    assert np.bincount(val_targets, minlength=100).tolist() == [3] * 100


def test_stratified_split_is_seeded() -> None:
    targets = np.repeat(np.arange(100), 10)
    first = stratified_split_indices(targets, val_per_class=3, seed=42)
    repeated = stratified_split_indices(targets, val_per_class=3, seed=42)
    different = stratified_split_indices(targets, val_per_class=3, seed=7)
    assert first == repeated
    assert first != different


def test_stratified_split_rejects_invalid_parameters() -> None:
    targets = np.repeat(np.arange(100), 10)
    with pytest.raises(ValueError, match="at least 1"):
        stratified_split_indices(targets, val_per_class=0, seed=42)
    with pytest.raises(ValueError, match="cannot hold"):
        stratified_split_indices(targets, val_per_class=10, seed=42)


def test_cifar_datasets_have_separate_transforms(fake_cifar: Path) -> None:
    train_dataset, val_dataset, test_dataset = get_cifar100_datasets(
        fake_cifar, val_per_class=4, seed=42, download=False
    )
    assert len(train_dataset) == 600
    assert len(val_dataset) == 400
    assert len(test_dataset) == 400
    assert train_dataset.base is val_dataset.base
    assert train_dataset.transform is not val_dataset.transform

    train_first, _ = train_dataset[0]
    assert any(not torch.equal(train_first, train_dataset[0][0]) for _ in range(5))

    val_first, _ = val_dataset[0]
    val_second, _ = val_dataset[0]
    assert torch.equal(val_first, val_second)
    test_first, _ = test_dataset[0]
    test_second, _ = test_dataset[0]
    assert torch.equal(test_first, test_second)

    assert train_first.shape == (3, 32, 32)
    assert train_first.dtype == torch.float32


def test_cifar_test_split_is_untouched(fake_cifar: Path) -> None:
    _, _, test_dataset = get_cifar100_datasets(fake_cifar, val_per_class=4, seed=42, download=False)
    assert len(test_dataset) == 400
    assert test_dataset.targets == [index // 4 for index in range(400)]


def test_cifar_dataloaders_shapes(fake_cifar: Path) -> None:
    train_loader, val_loader, test_loader = get_cifar100_dataloaders(
        fake_cifar,
        batch_size=64,
        eval_batch_size=128,
        num_workers=0,
        val_per_class=4,
        seed=42,
        download=False,
        pin_memory=False,
    )
    inputs, targets = next(iter(train_loader))
    assert inputs.shape == (64, 3, 32, 32)
    assert targets.shape == (64,)
    val_inputs, _ = next(iter(val_loader))
    assert val_inputs.shape == (128, 3, 32, 32)
    assert len(test_loader.dataset) == 400


def test_cifar_stats(fake_cifar: Path) -> None:
    stats = compute_cifar100_stats(fake_cifar, val_per_class=4, seed=42, download=False)
    assert stats["dataset"] == "cifar100"
    assert stats["num_classes"] == 100
    assert stats["image_shape"] == [3, 32, 32]
    assert stats["image_dtype"] == "float32"
    assert stats["splits"]["train"]["size"] == 600
    assert stats["splits"]["val"]["size"] == 400
    assert stats["splits"]["test"]["size"] == 400
    assert stats["splits"]["train"]["class_counts"] == [6] * 100
    assert stats["splits"]["val"]["class_counts"] == [4] * 100
    assert stats["splits"]["test"]["class_counts"] == [4] * 100
    assert stats["splits"]["train"]["class_counts_min"] == 6
    assert stats["splits"]["val"]["class_counts_max"] == 4
    assert len(stats["channel_mean"]) == 3
    assert len(stats["channel_std"]) == 3
    assert stats["normalize"]["mean"] == list(CIFAR100_MEAN)
    assert stats["normalize"]["std"] == list(CIFAR100_STD)
    assert stats["finite_check"]["nan_count"] == 0
    assert stats["finite_check"]["inf_count"] == 0
    json.dumps(stats)
