"""GoBreed exploratory split. The reviewed Ongole 2 group is temporarily excluded."""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT = ROOT / "Working Split"
MANIFEST_SHA256 = "42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4"
CLASSES = ("Bargur", "Gir", "Hallikar", "Ongole", "Tharparkar")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
SPLITS = {"train": 2928, "val": 605, "test": 631}
SIDE = 224
# Same normalization as Experiment 21.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
_MEAN = np.array(MEAN, dtype=np.float32)[:, None, None]
_STD = np.array(STD, dtype=np.float32)[:, None, None]


@dataclass(frozen=True)
class Geometry:
    orientation: int
    source_mode: str
    source_width: int
    source_height: int
    clockwise_degrees: int
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int
    right: int
    bottom: int


ORIENTATION_SHA256 = "4b9003c89fc6ff0616b3be0170009c2aab0288f9cac53f31c5b57842a707dd40"


def _orientation_table() -> dict[str, int]:
    # Reviewed camera orientation only. No breed or split information is used.
    raw = Path(__file__).with_name("orientation.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIENTATION_SHA256:
        raise ValueError("Unexpected orientation table.")
    data = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    return {r["source_sha256"]: int(r["clockwise_degrees"]) for r in data}


ROTATIONS = _orientation_table()


def _prepare(image: Image.Image, sha256: str | None = None) -> tuple[torch.Tensor, Geometry]:
    """Apply EXIF before measuring. Round to the nearest pixel, preserving every edge."""
    orientation = int(image.getexif().get(274, 1))
    rgb = ImageOps.exif_transpose(image)
    if rgb.mode != "RGB":
        rgb = rgb.convert("RGB")
    source_width, source_height = rgb.size
    turn = ROTATIONS.get(sha256, 0)
    if turn == 90:
        rgb = rgb.transpose(Image.Transpose.ROTATE_270)
    elif turn:
        raise ValueError(f"Unexpected orientation {turn}")
    width, height = rgb.size
    longest = max(width, height)
    w = max(1, (width * SIDE + longest // 2) // longest)
    h = max(1, (height * SIDE + longest // 2) // longest)
    left, top = (SIDE - w) // 2, (SIDE - h) // 2
    info = Geometry(orientation, image.mode, source_width, source_height, turn,
                    width, height, w, h, left, top, SIDE - left - w, SIDE - top - h)

    resized = rgb.resize((w, h), Image.Resampling.BICUBIC)
    # Zero in normalized space is exactly the channel mean before normalization.
    chw = np.zeros((3, SIDE, SIDE), dtype=np.float32)
    pixels = chw[:, top:top + h, left:left + w]
    pixels[:] = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1)
    pixels /= np.float32(255.0)
    pixels -= _MEAN
    pixels /= _STD
    return torch.from_numpy(chw), info


def preprocess(image: Image.Image, *, source_sha256: str | None = None) -> torch.Tensor:
    """Convert an RGB input to CHW. Supply the file hash for pilot orientation corrections."""
    return _prepare(image, source_sha256)[0]


def read_manifest(directory: Path | str = DEFAULT_SPLIT) -> list[dict[str, str]]:
    """Keep train, validation and test attached to the verified local working split."""
    raw = (Path(directory) / "manifest.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected split manifest. Recheck the split before using this working split.")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    if Counter(r["split"] for r in rows) != SPLITS:
        raise ValueError("Unexpected split counts.")
    if not ROTATIONS.keys() <= {r["sha256"] for r in rows}:
        raise ValueError("Orientation records do not belong to the working split.")
    return rows


class GoBreedDataset(Dataset):
    """One locked split at a time. Read and transform each photo only when requested."""

    classes = CLASSES
    class_to_idx = CLASS_TO_ID

    def __init__(self, split: str, directory: Path | str = DEFAULT_SPLIT):
        if split not in SPLITS:
            raise ValueError(f"Choose one of {tuple(SPLITS)}, received {split!r}.")
        self.directory = Path(directory).resolve()
        self.split = split
        self.rows = [row for row in read_manifest(self.directory) if row["split"] == split]
        self.targets = [CLASS_TO_ID[row["breed"]] for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def inspect(self, index: int) -> tuple[torch.Tensor, int, Geometry]:
        row = self.rows[index]
        path = self.directory / row["relative_path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected source bytes at {path}")
        with Image.open(io.BytesIO(data)) as image:
            tensor, geometry = _prepare(image, row["sha256"])
        if (geometry.source_width, geometry.source_height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Oriented dimensions disagree with the manifest at {path}")
        return tensor, self.targets[index], geometry

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        tensor, target, _ = self.inspect(index)
        return tensor, target


def make_loader(split: str, batch_size: int = 32, *, seed: int = 42,
                workers: int = 0, directory: Path | str = DEFAULT_SPLIT) -> DataLoader:
    """Shuffle training order only. Never discard the last, incomplete batch."""
    return DataLoader(
        GoBreedDataset(split, directory),
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=workers,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )
