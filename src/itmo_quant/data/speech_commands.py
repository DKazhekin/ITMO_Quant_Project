"""Google Speech Commands v0.02 keyword-spotting dataset (12-class task).

The 12-class benchmark (``v2-12``) keeps the ten core commands and adds an
``unknown`` class built from the remaining words and a ``silence`` class built
from the background-noise recordings.  Official ``validation_list.txt`` and
``testing_list.txt`` assignments are used verbatim, so no speaker leaks between
splits.

Clips are converted to log-Mel spectrograms of shape ``(1, 64, 64)`` and cached
on disk.  Normalization statistics are computed from the training split only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import tarfile
import tempfile
import urllib.request
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from torchaudio.transforms import MelSpectrogram
from tqdm import tqdm

COMMANDS_10: tuple[str, ...] = (
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
)
CLASSES_12: tuple[str, ...] = (*COMMANDS_10, "unknown", "silence")

UNKNOWN_CLASS = "unknown"
SILENCE_CLASS = "silence"
UNKNOWN_INDEX = CLASSES_12.index(UNKNOWN_CLASS)
SILENCE_INDEX = CLASSES_12.index(SILENCE_CLASS)
BACKGROUND_NOISE_DIR = "_background_noise_"
DATASET_DIRNAME = "speech_commands_v0.02"
ARCHIVE_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
EXTRACTION_MARKER = ".extraction_complete.json"
CACHE_VERSION = 1

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 16_000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 250
N_MELS = 64
MEL_FRAMES = 64
F_MIN = 20.0
F_MAX = 7600.0
LOG_EPS = 1e-6

SILENCE_GAIN_MAX = 0.5
SILENCE_ZERO_RATIO = 0.1
SILENCE_MARGIN = CLIP_SAMPLES
SPLIT_FRACTIONS: dict[str, tuple[float, float]] = {
    "train": (0.0, 0.75),
    "val": (0.75, 0.875),
    "test": (0.875, 1.0),
}
SPLITS: tuple[str, ...] = ("train", "val", "test")
_SPLIT_SALT: dict[str, int] = {"train": 1, "val": 2, "test": 3}


# ---------------------------------------------------------------------------
# Dataset acquisition
# ---------------------------------------------------------------------------


def _dataset_root(data_dir: str | Path) -> Path:
    return Path(data_dir) / DATASET_DIRNAME


def _looks_extracted(root: Path) -> bool:
    if not root.is_dir():
        return False
    required = [root / "validation_list.txt", root / "testing_list.txt"]
    if not all(path.is_file() for path in required):
        return False
    if not (root / BACKGROUND_NOISE_DIR).is_dir():
        return False
    return all((root / word).is_dir() for word in COMMANDS_10)


def _write_marker(root: Path) -> None:
    marker = root / EXTRACTION_MARKER
    payload = {"source": ARCHIVE_URL, "dataset": DATASET_DIRNAME, "version": CACHE_VERSION}
    marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        with (
            destination.open("wb") as handle,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=DATASET_DIRNAME,
                disable=None,
            ) as progress,
        ):
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                progress.update(len(chunk))


def _find_extracted_root(directory: Path) -> Path | None:
    candidates = [directory, *(path for path in directory.iterdir() if path.is_dir())]
    for candidate in candidates:
        if (candidate / "validation_list.txt").is_file() and (
            candidate / "testing_list.txt"
        ).is_file():
            return candidate
    return None


def _extract_archive(archive: Path, destination: Path) -> Path:
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(destination, filter="data")
    except tarfile.TarError as error:
        raise RuntimeError(f"failed to extract {archive}; the download may be corrupt") from error
    extracted = _find_extracted_root(destination)
    if extracted is None:
        raise RuntimeError(f"archive {archive} does not contain the dataset files")
    return extracted


def ensure_speech_commands(
    data_dir: str | Path,
    download: bool = True,
    keep_archive: bool = False,
) -> Path:
    """Return the extracted dataset root, downloading it when necessary."""
    data_path = Path(data_dir)
    root = _dataset_root(data_path)

    if _looks_extracted(root):
        if not (root / EXTRACTION_MARKER).is_file():
            _write_marker(root)
        return root

    if root.exists():
        raise RuntimeError(
            f"{root} exists but does not look like a complete {DATASET_DIRNAME} extraction; "
            "remove it or extract the archive manually"
        )
    if not download:
        raise FileNotFoundError(f"{root} not found; pass download=True to fetch {ARCHIVE_URL}")

    data_path.mkdir(parents=True, exist_ok=True)
    archive = data_path / f"{DATASET_DIRNAME}.tar.gz"
    partial = archive.with_suffix(archive.suffix + ".part")
    _download(ARCHIVE_URL, partial)
    os.replace(partial, archive)

    temporary = Path(tempfile.mkdtemp(prefix=f".{DATASET_DIRNAME}.", dir=data_path))
    try:
        extracted = _extract_archive(archive, temporary)
        os.replace(extracted, root)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)

    if not keep_archive:
        archive.unlink(missing_ok=True)
    _write_marker(root)
    return root


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------


def load_waveform(path: str | Path) -> torch.Tensor:
    """Read a WAV file as a mono float32 waveform at 16 kHz.

    ``soundfile`` is used instead of ``torchaudio.load`` to avoid the optional
    ``torchcodec`` backend requirement.
    """
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    waveform = waveform.mean(dim=0)
    if sample_rate != SAMPLE_RATE and waveform.numel() > 0:
        waveform = torchaudio.functional.resample(
            waveform.unsqueeze(0), sample_rate, SAMPLE_RATE
        ).squeeze(0)
    return waveform


def fix_length(waveform: torch.Tensor, length: int = CLIP_SAMPLES) -> torch.Tensor:
    """Zero-pad or center-crop a waveform to exactly ``length`` samples."""
    if waveform.numel() < length:
        return F.pad(waveform, (0, length - waveform.numel()))
    if waveform.numel() > length:
        start = (waveform.numel() - length) // 2
        return waveform[start : start + length].contiguous()
    return waveform


def load_clip(path: str | Path) -> torch.Tensor:
    """Read a WAV file as an exactly one-second mono waveform."""
    return fix_length(load_waveform(path))


def build_mel_transform() -> MelSpectrogram:
    """Build the log-Mel spectrogram front end used for every clip."""
    return MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX,
        center=True,
        power=2.0,
    )


def waveform_to_log_mel(waveform: torch.Tensor, mel: MelSpectrogram) -> torch.Tensor:
    """Convert a one-second waveform to a ``(1, 64, 64)`` log-Mel spectrogram."""
    spectrogram = mel(waveform.reshape(1, 1, -1))
    spectrogram = spectrogram[:, :, :, :MEL_FRAMES]
    return torch.log(spectrogram.clamp_min(LOG_EPS))


def _log_mels_for_batch(waveforms: Sequence[torch.Tensor], mel: MelSpectrogram) -> torch.Tensor:
    batch = torch.stack(list(waveforms)).unsqueeze(1)
    spectrogram = mel(batch)[:, :, :, :MEL_FRAMES]
    if tuple(spectrogram.shape[1:]) != (1, N_MELS, MEL_FRAMES):
        raise RuntimeError(
            "unexpected spectrogram shape "
            f"{tuple(spectrogram.shape[1:])}, expected {(1, N_MELS, MEL_FRAMES)}"
        )
    return torch.log(spectrogram.clamp_min(LOG_EPS))


# ---------------------------------------------------------------------------
# Split scanning and class construction
# ---------------------------------------------------------------------------


def _read_file_list(path: Path) -> set[str]:
    entries: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().replace("\\", "/").lstrip("/")
        if line:
            entries.add(line)
    return entries


def _iter_wav_files(root: Path) -> list[str]:
    files: list[str] = []
    for path in sorted(root.rglob("*.wav")):
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] == BACKGROUND_NOISE_DIR:
            continue
        files.append(relative.as_posix())
    return files


def scan_official_splits(root: Path) -> dict[str, list[str]]:
    """Assign files to splits using the official validation and testing lists."""
    all_files = _iter_wav_files(root)
    all_file_set = set(all_files)
    validation = _read_file_list(root / "validation_list.txt")
    testing = _read_file_list(root / "testing_list.txt")

    overlap = validation & testing
    if overlap:
        raise ValueError(
            f"{len(overlap)} files appear in both validation and testing lists, "
            f"e.g. {sorted(overlap)[:3]}"
        )
    missing = (validation | testing) - all_file_set
    if missing:
        warnings.warn(
            f"{len(missing)} files from the official lists are absent from disk, "
            f"e.g. {sorted(missing)[:3]}",
            stacklevel=2,
        )

    splits = {
        "train": sorted(all_file_set - validation - testing),
        "val": sorted(all_file_set & validation),
        "test": sorted(all_file_set & testing),
    }
    for split, files in splits.items():
        if not files:
            raise ValueError(f"split '{split}' contains no WAV files")

    speaker_splits: dict[str, set[str]] = {}
    for split, files in splits.items():
        speakers: set[str] = set()
        for rel in files:
            stem = Path(rel).stem
            if "_nohash_" in stem:
                speakers.add(stem.split("_nohash_", 1)[0])
        speaker_splits[split] = speakers
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = speaker_splits[left] & speaker_splits[right]
        if shared:
            raise ValueError(
                f"{len(shared)} speakers appear in both '{left}' and '{right}' splits, "
                f"e.g. {sorted(shared)[:3]}"
            )
    return splits


def _group_by_word(files: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for relative in files:
        word = relative.split("/", 1)[0]
        groups.setdefault(word, []).append(relative)
    return {word: sorted(paths) for word, paths in sorted(groups.items())}


def _average_core_count(files_by_word: dict[str, list[str]]) -> int:
    counts = [len(files_by_word.get(word, [])) for word in COMMANDS_10]
    missing = [word for word, count in zip(COMMANDS_10, counts) if count == 0]
    if missing:
        raise ValueError(f"split is missing core command files: {missing}")
    return round(sum(counts) / len(COMMANDS_10))


def _unknown_words(files_by_word: dict[str, list[str]]) -> list[str]:
    return [
        word
        for word in sorted(files_by_word)
        if word not in COMMANDS_10 and word != BACKGROUND_NOISE_DIR
    ]


def _select_unknown_files(
    files_by_word: dict[str, list[str]],
    unknown_words: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    """Sample ``count`` unknown-word files, spread as evenly as possible."""
    if count == 0:
        return []
    if not unknown_words:
        raise ValueError("no non-core words are available for the unknown class")

    capacities = {word: len(files_by_word[word]) for word in unknown_words}
    order = [unknown_words[index] for index in rng.permutation(len(unknown_words))]
    quotas = dict.fromkeys(unknown_words, 0)
    remaining = count
    while remaining > 0:
        progressed = False
        for word in order:
            if remaining == 0:
                break
            if quotas[word] < capacities[word]:
                quotas[word] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            available = sum(capacities.values())
            raise ValueError(f"cannot sample {count} unknown files, only {available} are available")

    selected: list[str] = []
    for word in unknown_words:
        quota = quotas[word]
        if quota == 0:
            continue
        candidates = files_by_word[word]
        for index in rng.permutation(len(candidates))[:quota]:
            selected.append(candidates[int(index)])
    return selected


@dataclass(frozen=True)
class SilenceSpec:
    """Description of one silence clip cut from a background-noise recording."""

    file: str
    start: int
    gain: float


def _load_background_noise(root: Path) -> dict[str, torch.Tensor]:
    noise_dir = root / BACKGROUND_NOISE_DIR
    waveforms: dict[str, torch.Tensor] = {}
    for path in sorted(noise_dir.glob("*.wav")):
        relative = path.relative_to(root).as_posix()
        waveforms[relative] = load_waveform(path)
    if not waveforms:
        raise FileNotFoundError(f"no background-noise WAV files found in {noise_dir}")
    return waveforms


def _segment_bounds(num_frames: int, split: str) -> tuple[int, int] | None:
    """Non-overlapping time window reserved for ``split`` within a noise file."""
    low_fraction, high_fraction = SPLIT_FRACTIONS[split]
    start = round(low_fraction * num_frames)
    end = round(high_fraction * num_frames)
    if split in ("val", "test"):
        start += SILENCE_MARGIN
    start = min(max(start, 0), num_frames)
    end = min(max(end, 0), num_frames)
    if end - start < CLIP_SAMPLES:
        return None
    return start, end


def _noise_segments(
    noise_waveforms: dict[str, torch.Tensor], split: str
) -> list[tuple[str, int, int]]:
    segments: list[tuple[str, int, int]] = []
    for relative in sorted(noise_waveforms):
        bounds = _segment_bounds(int(noise_waveforms[relative].shape[0]), split)
        if bounds is None:
            warnings.warn(
                f"background-noise file '{relative}' is too short for the "
                f"'{split}' silence segment and is skipped",
                stacklevel=2,
            )
            continue
        segments.append((relative, bounds[0], bounds[1]))
    if not segments:
        raise ValueError(f"no background-noise file is long enough to build '{split}' silence")
    return segments


def _sample_silence_specs(
    segments: Sequence[tuple[str, int, int]],
    count: int,
    rng: np.random.Generator,
    zero_ratio: float = SILENCE_ZERO_RATIO,
    gain_max: float = SILENCE_GAIN_MAX,
) -> list[SilenceSpec]:
    """Sample ``count`` one-second windows confined to the split's time ranges."""
    if count == 0:
        return []
    if not segments:
        raise ValueError("no background-noise segments available for silence sampling")

    specs: list[SilenceSpec] = []
    for index in range(count):
        relative, start, end = segments[index % len(segments)]
        offset = int(rng.integers(start, end - CLIP_SAMPLES + 1))
        gain = 0.0 if rng.random() < zero_ratio else float(rng.uniform(0.0, gain_max))
        specs.append(SilenceSpec(file=relative, start=offset, gain=gain))
    return specs


@dataclass
class _Entry:
    path: str
    label: int
    waveform: torch.Tensor | None = None


def _build_split_entries(
    split: str,
    files: Sequence[str],
    noise_waveforms: dict[str, torch.Tensor],
    rng: np.random.Generator,
) -> tuple[list[_Entry], list[str], list[SilenceSpec]]:
    """Assemble ordered entries for one split: core words, unknown, silence."""
    files_by_word = _group_by_word(files)
    average_core = _average_core_count(files_by_word)
    unknown_files = _select_unknown_files(
        files_by_word, _unknown_words(files_by_word), average_core, rng
    )
    silence_specs = _sample_silence_specs(
        _noise_segments(noise_waveforms, split), average_core, rng
    )

    entries: list[_Entry] = []
    entry_paths: list[str] = []
    for label, word in enumerate(COMMANDS_10):
        for relative in files_by_word[word]:
            entries.append(_Entry(path=relative, label=label))
            entry_paths.append(relative)

    for relative in unknown_files:
        entries.append(_Entry(path=relative, label=UNKNOWN_INDEX))
        entry_paths.append(relative)

    for spec in silence_specs:
        waveform = noise_waveforms[spec.file][spec.start : spec.start + CLIP_SAMPLES]
        if spec.gain == 0.0:
            waveform = torch.zeros(CLIP_SAMPLES)
        else:
            waveform = waveform * spec.gain
        entries.append(_Entry(path=spec.file, label=SILENCE_INDEX, waveform=waveform))
        entry_paths.append(spec.file)

    return entries, entry_paths, silence_specs


def _entries_to_log_mels(
    entries: Sequence[_Entry],
    root: Path,
    mel: MelSpectrogram,
    batch_size: int = 256,
    description: str = "",
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for batch_start in tqdm(range(0, len(entries), batch_size), desc=description, disable=None):
        batch = entries[batch_start : batch_start + batch_size]
        waveforms = [
            entry.waveform if entry.waveform is not None else load_clip(root / entry.path)
            for entry in batch
        ]
        for entry, waveform in zip(batch, waveforms):
            if waveform.shape != (CLIP_SAMPLES,):
                raise RuntimeError(
                    f"unexpected waveform shape {tuple(waveform.shape)} for {entry.path}"
                )
        chunks.append(_log_mels_for_batch(waveforms, mel))
    if not chunks:
        return torch.empty((0, 1, N_MELS, MEL_FRAMES), dtype=torch.float32)
    return torch.cat(chunks)


# ---------------------------------------------------------------------------
# Cache construction
# ---------------------------------------------------------------------------


def _split_lists_digest(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for filename in ("validation_list.txt", "testing_list.txt"):
        file_path = root / filename
        digests[filename] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digests


def _cache_config(seed: int, root: Path | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "version": CACHE_VERSION,
        "dataset": DATASET_DIRNAME,
        "classes": list(CLASSES_12),
        "seed": seed,
        "sample_rate": SAMPLE_RATE,
        "clip_samples": CLIP_SAMPLES,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "mel_frames": MEL_FRAMES,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "center": True,
        "power": 2.0,
        "log_eps": LOG_EPS,
        "silence_gain_max": SILENCE_GAIN_MAX,
        "silence_zero_ratio": SILENCE_ZERO_RATIO,
        "silence_margin": SILENCE_MARGIN,
        "split_fractions": {split: list(value) for split, value in SPLIT_FRACTIONS.items()},
    }
    if (
        root is not None
        and (root / "validation_list.txt").is_file()
        and (root / "testing_list.txt").is_file()
    ):
        config["split_lists_sha256"] = _split_lists_digest(root)
    return config


def cache_path_for(data_dir: str | Path, seed: int) -> Path:
    """Return the on-disk cache path for a given seed."""
    return Path(data_dir) / "cache" / f"speech_commands_v2_12_seed{seed}_mel64x64.pt"


def _load_cache(path: Path, config: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        cache = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError):
        # A corrupted or incompatible cache is rebuilt from the dataset.
        return None
    if not isinstance(cache, dict):
        return None
    if cache.get("config") != config:
        return None
    required = [
        "train_x",
        "train_y",
        "val_x",
        "val_y",
        "test_x",
        "test_y",
        "norm_mean",
        "norm_std",
        "classes",
        "split_files",
        "split_sizes",
        "class_counts",
        "silence_specs",
    ]
    if any(key not in cache for key in required):
        return None
    return cache


def _chunked_mean_std(tensor: torch.Tensor, chunk_size: int = 4096) -> tuple[float, float]:
    """Population mean and standard deviation computed in chunks."""
    total = 0.0
    total_squared = 0.0
    count = 0
    for start in range(0, tensor.shape[0], chunk_size):
        chunk = tensor[start : start + chunk_size].double()
        total += float(chunk.sum())
        total_squared += float((chunk * chunk).sum())
        count += chunk.numel()
    if count == 0:
        raise RuntimeError("cannot compute statistics of an empty tensor")
    mean = total / count
    variance = max(total_squared / count - mean * mean, 0.0)
    return mean, math.sqrt(variance)


def _build_cache(root: Path, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    split_files = scan_official_splits(root)
    noise_waveforms = _load_background_noise(root)
    mel = build_mel_transform()

    log_mels: dict[str, torch.Tensor] = {}
    labels: dict[str, torch.Tensor] = {}
    files_by_split: dict[str, list[str]] = {}
    silence_specs: dict[str, list[dict[str, Any]]] = {}

    for split in SPLITS:
        rng = np.random.default_rng([seed, _SPLIT_SALT[split]])
        entries, entry_paths, specs = _build_split_entries(
            split, split_files[split], noise_waveforms, rng
        )
        log_mels[split] = _entries_to_log_mels(
            entries, root, mel, description=f"{split} spectrograms"
        )
        labels[split] = torch.tensor([entry.label for entry in entries], dtype=torch.long)
        files_by_split[split] = entry_paths
        silence_specs[split] = [asdict(spec) for spec in specs]

    norm_mean, norm_std = _chunked_mean_std(log_mels["train"])
    if not math.isfinite(norm_mean) or not math.isfinite(norm_std):
        raise RuntimeError("non-finite spectrogram statistics on the training split")
    if norm_std <= 1e-12:
        norm_std = 1.0

    cache: dict[str, Any] = {
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "classes": list(CLASSES_12),
        "config": config,
        "split_files": files_by_split,
        "split_sizes": {split: int(labels[split].numel()) for split in SPLITS},
        "class_counts": {
            split: torch.bincount(labels[split], minlength=len(CLASSES_12)).tolist()
            for split in SPLITS
        },
        "silence_specs": silence_specs,
    }
    for split in SPLITS:
        normalized = (log_mels[split] - norm_mean) / norm_std
        cache[f"{split}_x"] = normalized.to(torch.float16)
        cache[f"{split}_y"] = labels[split]
    return cache


def build_or_load_speech_commands_cache(
    data_dir: str | Path,
    seed: int = 42,
    download: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build the spectrogram cache on first use, otherwise load it from disk.

    The returned dictionary contains ``{split}_x`` (normalized ``float16``
    spectrograms), ``{split}_y`` labels, the exact training ``norm_mean`` and
    ``norm_std``, the class list, split metadata and the effective config.
    """
    cache_path = cache_path_for(data_dir, seed)
    dataset_root = Path(data_dir) / DATASET_DIRNAME
    config = _cache_config(seed, dataset_root if dataset_root.is_dir() else None)

    if not force_rebuild:
        cached = _load_cache(cache_path, config)
        if cached is not None:
            cached["cache_path"] = str(cache_path)
            return cached

    root = ensure_speech_commands(data_dir, download=download)
    config = _cache_config(seed, root)
    if not force_rebuild:
        cached = _load_cache(cache_path, config)
        if cached is not None:
            cached["cache_path"] = str(cache_path)
            return cached
    cache = _build_cache(root, seed, config)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(cache, temporary)
    os.replace(temporary, cache_path)

    cache["cache_path"] = str(cache_path)
    return cache


# ---------------------------------------------------------------------------
# Datasets and data loaders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecAugmentConfig:
    """Mild SpecAugment parameters for training-time augmentation."""

    time_mask_width: int = 8
    freq_mask_width: int = 8
    max_time_shift: int = 4


def _random_int(generator: torch.Generator | None, low: int, high: int) -> int:
    return int(torch.randint(low, high, (1,), generator=generator).item())


def spec_augment(
    sample: torch.Tensor,
    config: SpecAugmentConfig | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply time shift, frequency masking and time masking to one spectrogram."""
    config = config or SpecAugmentConfig()
    augmented = sample.clone()

    if config.max_time_shift > 0:
        shift = _random_int(generator, -config.max_time_shift, config.max_time_shift + 1)
        if shift > 0:
            augmented = torch.cat(
                [torch.zeros_like(augmented[..., :shift]), augmented[..., :-shift]], dim=-1
            )
        elif shift < 0:
            width = -shift
            augmented = torch.cat(
                [augmented[..., width:], torch.zeros_like(augmented[..., :width])], dim=-1
            )

    if config.freq_mask_width > 0:
        width = _random_int(generator, 0, config.freq_mask_width + 1)
        if width > 0:
            start = _random_int(generator, 0, N_MELS - width + 1)
            augmented[..., start : start + width, :] = 0.0

    if config.time_mask_width > 0:
        width = _random_int(generator, 0, config.time_mask_width + 1)
        if width > 0:
            start = _random_int(generator, 0, MEL_FRAMES - width + 1)
            augmented[..., start : start + width] = 0.0

    return augmented


class SpeechCommandsDataset(Dataset[tuple[torch.Tensor, int]]):
    """In-memory log-Mel spectrograms for one Speech Commands split."""

    def __init__(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        classes: Sequence[str] = CLASSES_12,
        *,
        augment: bool = False,
        augment_config: SpecAugmentConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                f"features and labels differ in length: {features.shape[0]} vs {labels.shape[0]}"
            )
        if tuple(features.shape[1:]) != (1, N_MELS, MEL_FRAMES):
            raise ValueError(
                f"unexpected feature shape {tuple(features.shape[1:])}, "
                f"expected {(1, N_MELS, MEL_FRAMES)}"
            )
        self.features = features
        self.labels = labels
        self.classes = tuple(classes)
        self.augment = augment
        self.augment_config = augment_config or SpecAugmentConfig()
        self.generator = generator

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.features[index].to(torch.float32)
        if self.augment:
            sample = spec_augment(sample, self.augment_config, self.generator)
        return sample, int(self.labels[index])


def get_speech_commands_datasets(
    data_dir: str | Path,
    seed: int = 42,
    download: bool = True,
    augment: bool = True,
    force_rebuild: bool = False,
) -> tuple[SpeechCommandsDataset, SpeechCommandsDataset, SpeechCommandsDataset]:
    """Load ``(train, val, test)`` datasets; augmentation applies to train only."""
    cache = build_or_load_speech_commands_cache(
        data_dir, seed=seed, download=download, force_rebuild=force_rebuild
    )
    classes = tuple(cache["classes"])
    train_dataset = SpeechCommandsDataset(
        cache["train_x"], cache["train_y"], classes, augment=augment
    )
    val_dataset = SpeechCommandsDataset(cache["val_x"], cache["val_y"], classes)
    test_dataset = SpeechCommandsDataset(cache["test_x"], cache["test_y"], classes)
    return train_dataset, val_dataset, test_dataset


def get_speech_commands_dataloaders(
    data_dir: str | Path,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    seed: int = 42,
    download: bool = True,
    augment: bool = True,
    pin_memory: bool = True,
    force_rebuild: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build ``(train, val, test)`` data loaders for Speech Commands v2-12."""
    train_dataset, val_dataset, test_dataset = get_speech_commands_datasets(
        data_dir,
        seed=seed,
        download=download,
        augment=augment,
        force_rebuild=force_rebuild,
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


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def compute_speech_commands_stats(
    data_dir: str | Path,
    seed: int = 42,
    download: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Compute summary statistics over the cached Speech Commands spectrograms."""
    cache = build_or_load_speech_commands_cache(
        data_dir, seed=seed, download=download, force_rebuild=force_rebuild
    )
    classes = list(cache["classes"])

    splits: dict[str, Any] = {}
    nan_total = 0
    inf_total = 0
    normalized_train_mean: float | None = None
    normalized_train_std: float | None = None

    for split in SPLITS:
        features = cache[f"{split}_x"]
        labels = cache[f"{split}_y"]
        nan_count = int(torch.isnan(features).sum())
        inf_count = int(torch.isinf(features).sum())
        nan_total += nan_count
        inf_total += inf_count

        counts = torch.bincount(labels, minlength=len(classes)).tolist()
        size = int(labels.numel())
        silence_features = features[labels == SILENCE_INDEX]
        if silence_features.numel():
            flat = silence_features.reshape(silence_features.shape[0], -1)
            constant = (flat.amax(dim=1) - flat.amin(dim=1)) < 1e-6
            silence_constant_fraction = float(constant.float().mean())
        else:
            silence_constant_fraction = 0.0

        if split == "train":
            normalized_train_mean, normalized_train_std = _chunked_mean_std(features)

        splits[split] = {
            "size": size,
            "class_counts": [int(value) for value in counts],
            "class_counts_min": int(min(counts)),
            "class_counts_max": int(max(counts)),
            "unknown_fraction": counts[UNKNOWN_INDEX] / size,
            "silence_fraction": counts[SILENCE_INDEX] / size,
            "silence_constant_fraction": silence_constant_fraction,
            "nan_count": nan_count,
            "inf_count": inf_count,
        }

    if nan_total or inf_total:
        raise RuntimeError(f"speech spectrograms contain non-finite values: {nan_total} NaN")

    return {
        "dataset": DATASET_DIRNAME,
        "task": "v2-12",
        "classes": classes,
        "seed": seed,
        "spectrogram_shape": [1, N_MELS, MEL_FRAMES],
        "dtype": str(cache["train_x"].dtype).replace("torch.", ""),
        "splits": splits,
        "normalization": {
            "source_split": "train",
            "mean": float(cache["norm_mean"]),
            "std": float(cache["norm_std"]),
            "train_normalized_mean": normalized_train_mean,
            "train_normalized_std": normalized_train_std,
        },
        "cache_path": cache.get("cache_path"),
        "config": cache["config"],
    }
