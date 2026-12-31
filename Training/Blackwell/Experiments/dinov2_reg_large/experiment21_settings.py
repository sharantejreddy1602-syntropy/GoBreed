"""Experiment 21 training components. Nothing trains on import."""
from pathlib import Path
import json
import math
import torch

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "experiment21.json"
PROTOCOL = HERE / "screen_protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def candidate(protocol, initial_lr):
    import copy
    config = copy.deepcopy(protocol)
    check(initial_lr in config["learning_rate_selection"]["rates"], "Unregistered learning rate")
    config["optimizer"]["lr"] = initial_lr
    config["schedule"]["eta_min"] = initial_lr * config["schedule"]["eta_min_ratio"]
    return config


def load_config():
    c = read(CONFIG)
    check(c == candidate(read(PROTOCOL), c["optimizer"]["lr"]), "Settings differ from protocol")
    check(c["experiment"] == 21 and not c["data"]["test_access"], "Wrong experiment")
    return c


def make_components(net, c):
    """Use a fresh GoBreed model with the frozen backbone and the two head tensors."""
    check(tuple(net.info["class_order"]) == tuple(c["data"]["classes"]), "Wrong class order")
    check(net.info["repo"] == c["model"]["repository"] and net.info["revision"] == c["model"]["revision"]
          and net.info["sha256"]["model.safetensors"] == c["model"]["weights_sha256"], "Unexpected encoder")
    check(net.info["manifest_sha256"] == c["data"]["manifest_sha256"]
          and net.info["pipeline_sha256"] == c["data"]["pipeline_sha256"], "Unexpected input pipeline")
    check(net.info["seed"] == c["seed"] and net.info["encoder_dtype"] == "torch.bfloat16"
          and net.info["classifier_dtype"] == "torch.float32", "Precision or seed mismatch")
    check(not net.encoder.training and all(not p.requires_grad for p in net.encoder.parameters()),
          "Encoder must be frozen in evaluation mode")
    return head_components(net.head, c)


def head_components(head, c):
    import torch.nn as nn
    check(isinstance(head, nn.Linear) and (head.in_features, head.out_features) == (1024, 5),
          "Expected a plain five-class head")
    o, s, loss = c["optimizer"], c["schedule"], c["loss"]
    check(o["name"] == "AdamW" and s["name"] == "CosineAnnealingLR", "Unexpected recipe")
    check(loss["class_weights"] is None and not c["data"]["augmentation"], "Wrong baseline")
    criterion = nn.CrossEntropyLoss(label_smoothing=loss["label_smoothing"], reduction=loss["reduction"])
    optimizer = torch.optim.AdamW([
        {"params": [head.weight], "weight_decay": o["weight_decay"]},
        {"params": [head.bias], "weight_decay": o["bias_weight_decay"]}],
        lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=s["T_max"], eta_min=s["eta_min"])
    return criterion, optimizer, scheduler


class Selection:
    """Return (save_best, stop). Only strict F1 improvement resets the patience clock."""
    def __init__(self, config):
        self.rule = config["early_stopping"]
        self.highest_f1 = -1.0
        self.improved_at = 0
        self.best_key = None
        self.best_epoch = None

    def update(self, epoch, val_macro_f1, val_loss):
        check(0 <= val_macro_f1 <= 1 and math.isfinite(val_loss), "Invalid validation metrics")
        if val_macro_f1 > self.highest_f1 + self.rule["min_delta"]:
            self.highest_f1, self.improved_at = val_macro_f1, epoch
        key = (val_macro_f1, -val_loss, -epoch)
        save = self.best_key is None or key > self.best_key
        if save:
            self.best_key, self.best_epoch = key, epoch
        stop = (epoch >= self.rule["min_epochs"]
                and epoch - self.improved_at >= self.rule["patience_epochs"])
        return save, stop


def loaders(c):
    from gobreed_model import make_loader
    opts = dict(batch_size=c["loader"]["batch_size"], workers=c["loader"]["workers"], seed=c["seed"])
    return make_loader("train", **opts), make_loader("val", **opts)
