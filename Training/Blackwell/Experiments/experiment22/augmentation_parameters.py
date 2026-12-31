"""Experiment 22 reference sampler. Draw parameters only. No image or training code."""
from hashlib import sha256
from math import cos, sin, radians
from random import Random

KEYS = ("horizontal_flip", "rotation", "brightness", "contrast", "zoom_out", "translation")


def fit_frame(w, h, angle, zoom, dx, dy, side=224):
    """w,h describe the unpadded content in the reference resize. Edge coordinates."""
    c, s = abs(cos(radians(angle))), abs(sin(radians(angle)))
    rw, rh = w*c + h*s, w*s + h*c
    fit = min(1.0, (side - 2*abs(dx))/rw, (side - 2*abs(dy))/rh)
    scale = fit * zoom
    margin = min(side/2 - abs(dx) - rw*scale/2, side/2 - abs(dy) - rh*scale/2)
    return scale, margin


def draw(cfg, row, epoch):
    """Return None outside training, including for validation and test."""
    if row["split"] != "train":
        return None
    if not (1 <= epoch <= cfg["schedule"]["max_epochs"]):
        raise ValueError("Epoch outside the training schedule")
    aug = cfg["augmentation"]
    material = f"GoBreed|22|{cfg['seed']}|{epoch}|{row['source_sha256']}".encode("ascii")
    rng = Random(int.from_bytes(sha256(material).digest(), "big"))
    ops = aug["transforms"]
    active = tuple(name for name in KEYS if rng.random() < ops[name]["p"])

    def uniform(name, parameter, default):
        if name not in active:
            return default
        lo, hi = ops[name][parameter]
        return rng.uniform(lo, hi)

    angle = uniform("rotation", "degrees", 0.0)
    brightness = uniform("brightness", "factor", 1.0)
    contrast = uniform("contrast", "factor", 1.0)
    zoom = uniform("zoom_out", "factor", 1.0)
    dx, dy = 0, 0
    if "translation" in active:
        lo, hi = ops["translation"]["axis_pixels"]
        while dx == 0 and dy == 0:
            dx, dy = rng.randint(lo, hi), rng.randint(lo, hi)
    scale, margin = fit_frame(int(row["resized_width"]), int(row["resized_height"]),
                              angle, zoom, dx, dy, cfg["data"]["size"][0])
    return dict(active=active, flip="horizontal_flip" in active, degrees=angle,
                brightness=brightness, contrast=contrast, zoom_factor=zoom,
                dx=dx, dy=dy, scale=scale, edge_margin_px=margin)
