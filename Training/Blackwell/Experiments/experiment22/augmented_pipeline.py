"""Experiment 22: train-only views on the fixed GoBreed working split."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "Training/working/input_pipeline.py").is_file())
sys.path[:0] = [str(HERE), str(ROOT)]
from augmentation_parameters import draw
from Training.working import input_pipeline as base

CONFIG = HERE / "experiment22.json"
INDEX = Path(base.__file__).resolve().with_name("processed.csv")
SIDE = base.SIDE
CLASSES = base.CLASSES
MEAN = np.asarray(base.MEAN, np.float32)[:, None, None]
STD = np.asarray(base.STD, np.float32)[:, None, None]
CENTER = SIDE / 2.0
COORD = np.arange(SIDE, dtype=np.float64) + 0.5


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config():
    require(digest(CONFIG) == "07d071ed90c390e7680c0d68299c76a8c893662530834ad54f834249913ba261",
            "The finalized Experiment 22 configuration changed.")
    config = json.loads(CONFIG.read_bytes())
    require(digest(HERE / "augmentation_parameters.py") ==
            "497e0ef1542deaa1c79d47daf425860f4e4ec77436a7837415fd4bfff89e9957", "Sampler changed")
    require(digest(Path(base.__file__)) == config["data"]["pipeline_sha256"], "Baseline loader changed")
    require(digest(INDEX) == config["baseline"]["processed_index_sha256"], "Input index changed")
    require(base.MANIFEST_SHA256 == config["data"]["manifest_sha256"] and
            tuple(config["data"]["classes"]) == CLASSES and SIDE == 224, "Wrong split or input")
    return config


CFG = load_config()


def corrected(image, key):
    photo = ImageOps.exif_transpose(image)
    if photo.mode != "RGB":
        photo = photo.convert("RGB")
    turn = base.ROTATIONS.get(key, 0)
    require(turn in (0, 90), "Unexpected camera correction")
    return photo.transpose(Image.Transpose.ROTATE_270) if turn else photo


def color_adjust(image, brightness, contrast):
    """One combined lookup, with no intermediate clipping. Only photo pixels contribute."""
    if brightness == 1 and contrast == 1:
        return image
    mean = 0.0
    if contrast != 1:
        hist = np.asarray(image.histogram(), dtype=np.float64).reshape(3, 256)
        sums = hist @ np.arange(256, dtype=np.float64)
        mean = float(sums @ np.array([0.299, 0.587, 0.114])) * brightness / (255 * image.width * image.height)
    bright = np.arange(256, dtype=np.float64) * (brightness / 255)
    result = mean + contrast * (bright - mean)
    lut = np.rint(255 * result.clip(0, 1)).astype(np.uint8).tolist()
    return image.point(lut * 3)


def warp(image, width, height, view):
    """Inverse affine on pixel edges. Rotation positive CCW, translation in output pixels."""
    angle = math.radians(view["degrees"])
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = CENTER + view["dx"], CENTER + view["dy"]
    zoom = view["scale"]
    u, v = image.width / (width * zoom), image.height / (height * zoom)
    # A box covering one output pixel's source footprint suppresses downsampling aliasing.
    # This is a fixed prefilter at native resolution, with only one spatial resampling.
    if u > 1 or v > 1:
        image = image.filter(ImageFilter.BoxBlur((max(0., (u-1)/2), max(0., (v-1)/2))))
    if view["flip"]:
        u = -u
    a, b, d, e = u*c, -u*s, v*s, v*c
    affine = (a, b, image.width/2 - a*cx - b*cy,
              d, e, image.height/2 - d*cx - e*cy)
    canvas = image.transform((SIDE, SIDE), Image.Transform.AFFINE, affine,
                             resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
    # Determine the real photo support separately from RGB. A black cow is not padding.
    x, y = COORD[None, :] - cx, COORD[:, None] - cy
    inside = ((np.abs(c*x - s*y) < width*zoom/2) &
              (np.abs(s*x + c*y) < height*zoom/2))
    return canvas, inside


def render(photo, record, view):
    """Input has already been oriented. Return normalized float32 CHW and the photo mask."""
    require(photo.size == (int(record["width"]), int(record["height"])), "Orientation mismatch")
    w, h = int(record["resized_width"]), int(record["resized_height"])
    photo = color_adjust(photo, view["brightness"], view["contrast"])
    if view["degrees"] == 0 and view["scale"] == 1 and not (view["dx"] or view["dy"]):
        # Preserve the same odd-pixel padding convention as the reference loader.
        if view["flip"]:
            photo = photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        left, top = (SIDE-w)//2, (SIDE-h)//2
        canvas = Image.new("RGB", (SIDE, SIDE))
        canvas.paste(photo.resize((w, h), Image.Resampling.BICUBIC), (left, top))
        mask = np.zeros((SIDE, SIDE), dtype=bool)
        mask[top:top+h, left:left+w] = True
    else:
        canvas, mask = warp(photo, w, h, view)
    out = np.array(canvas, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32, order="C")
    out /= np.float32(255)
    out -= MEAN
    out /= STD
    out[:, ~mask] = 0
    return torch.from_numpy(out), mask


class TrainingViews(base.GoBreedDataset):
    def __init__(self, directory=base.DEFAULT_SPLIT):
        super().__init__("train", directory)
        self.epoch = 1
        with INDEX.open(encoding="utf-8-sig", newline="") as stream:
            self.records = [r for r in csv.DictReader(stream) if r["split"] == "train"]
        require(len(self.records) == len(self.rows) == 2928, "Training size mismatch")
        for row, rec, target in zip(self.rows, self.records, self.targets):
            require(row["sha256"] == rec["source_sha256"] and int(rec["class_id"]) == target and
                    row["relative_path"] == rec["relative_path"], "Training identity mismatch")

    def set_epoch(self, epoch):
        require(type(epoch) is int and 1 <= epoch <= CFG["schedule"]["max_epochs"], "Invalid epoch")
        self.epoch = epoch

    def parameters(self, index):
        return draw(CFG, self.records[index], self.epoch)

    def inspect(self, index):
        view = self.parameters(index)
        if not view["active"]:
            x, target, _ = super().inspect(index)
            return x, target, view
        row = self.rows[index]
        data = (self.directory / row["relative_path"]).read_bytes()
        require(hashlib.sha256(data).hexdigest() == row["sha256"], "Training photo changed")
        with Image.open(io.BytesIO(data)) as src:
            photo = corrected(src, row["sha256"])
            tensor, _ = render(photo, self.records[index], view)
        return tensor, self.targets[index], view


class TrainingLoader(DataLoader):
    """Refresh worker copies at iterator creation, without consuming the shuffle RNG."""
    def set_epoch(self, epoch):
        self.dataset.set_epoch(epoch)
        self.next_epoch = epoch

    def __iter__(self):
        self.dataset.set_epoch(self.next_epoch)
        self.next_epoch += 1
        return super().__iter__()


def make_loader(split, batch_size=32, *, seed=42, workers=2, directory=base.DEFAULT_SPLIT):
    require(seed == CFG["seed"], "Unexpected run seed")
    if split != "train":
        return base.make_loader(split, batch_size, seed=seed, workers=workers, directory=directory)
    dl = TrainingLoader(TrainingViews(directory), batch_size=batch_size, shuffle=True,
                        num_workers=workers, persistent_workers=False, drop_last=False,
                        generator=torch.Generator().manual_seed(seed))
    dl.set_epoch(1)
    return dl


def loaders(cfg):
    require(cfg == CFG, "Unexpected training configuration")
    opts = dict(batch_size=cfg["loader"]["batch_size"], seed=cfg["seed"], workers=cfg["loader"]["workers"])
    return make_loader("train", **opts), make_loader("val", **opts)
