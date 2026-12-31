"""Experiment 26. Train the last two DINOv2-L blocks, output LayerNorm and head.

Use the audited 24.a loader, batch loop and validation scoring unchanged.
All optimizer parameters and Adam moments are FP32. The encoder sees BF16
copies every step, so the first forward matches the frozen reference.
"""
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "experiment24"))
import train24 as t
from train24 import torch, check, v24, settings, sha, safe, now
from torch import nn

REFERENCE = "experiment24a-s42-20261230T072518Z"
REF = ROOT / "Results" / REFERENCE
BASE = HERE.parent / "dinov2_reg_large_4164"
PARTS = ("encoder.encoder.layer.22", "encoder.encoder.layer.23", "encoder.layernorm", "head")
PREFIXES = tuple(p + "." for p in PARTS)
PINNED = {
    BASE / "gobreed_model.py": "e311aace370a2ffb604336a4761ca00b63e49fbeb81fa5a0aca77b8297cc5db0",
    BASE / "experiment21_settings.py": "3020dc5796b29af795eb26dcc46ed7ccf05580c8ca2fba7312eb623e41127a78",
    BASE / "shared_gpu.py": "33a48b01b983e285df24da9a4603707df66b839f8e2b4772ace3d2157b0faf0e",
    BASE / "train_official.py": "d2a54c3028d6260ff6a3a1ecbf0c4c959d57d93d62d225ab2073bcf4c6170939",
    HERE.parent / "experiment24/views24.py": "6cc9407f44c7adba1b51e0f868c3997da285e60f51012dfca779c13ad1c04a00",
    HERE.parent / "experiment24/train24.py": "fa13b812dde373d9bf011dca10f0198ba75b0fcfcb75ab2410ed257a730fbe65",
    REF / "settings.json": "6fdf76ffecf02a591d32887ce76b142b38a023a7ca72a34785a86ab2c1d6850d",
    REF / "verified.json": "9ef78dc150209f86993898649d6fa564646d76c0b842b047b19b34b44b5ac6ab",
    REF / "epochs.json": "73f81c89f0146a8f37c2223d30449b19ee92ac3b3e1837501f6bf52b3890f84a",
}


def inputs():
    for p, h in PINNED.items():
        check(sha(p) == h, "Changed dependency " + str(p))
    cfg, train, val, records = v24.setup(REFERENCE)
    check(cfg == v24.js(REF / "settings.json") and v24.js(REF / "verified.json")["status"] == "PASS",
          "24.a configuration mismatch")
    check(train.dataset.mode == val.dataset.mode == "masked" and not cfg["data"]["test_access"], "view")
    return cfg, records


def loaders(records):
    return tuple(v24.loader(s, records, "masked") for s in ("train", "val"))


def seed_all():
    random.seed(42)
    torch.manual_seed(42)


def permitted(name):
    return name.startswith(PREFIXES)


def scope(net):
    return {n: p for n, p in net.named_parameters() if permitted(n)}


class PartialClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        original = t.build_model(encoder_dtype=torch.float32, seed=42)
        self.encoder, self.head = original.encoder, original.head
        check(len(self.encoder.encoder.layer) == 24 and isinstance(self.encoder.layernorm, nn.LayerNorm)
              and self.encoder.config.drop_path_rate == 0 and t.head_id(self.head) == t.HEAD_HASH,
              "Wrong encoder or head")
        self.encoder.embeddings.bfloat16()
        for block in self.encoder.encoder.layer[:22]:
            block.bfloat16()
        self.requires_grad_(False)
        for part in PARTS:
            self.get_submodule(part).requires_grad_(True)
        self.tail_names = tuple(n for n, p in self.encoder.named_parameters() if p.requires_grad)
        self.train()

    def train(self, mode=True):
        # The encoder container and frozen children stay in eval during training.
        super().train(mode)
        self.encoder.eval()
        for part in PARTS:
            self.get_submodule(part).train(mode)
        return self

    def forward(self, pixels):
        check(pixels.shape[1:] == (3, 224, 224) and not pixels.requires_grad, "Expected fixed input")
        # These differentiable casts keep the low-precision math of 24.a without
        # rounding away the small optimizer updates to the FP32 master weights.
        bf = {n: self.encoder.get_parameter(n).bfloat16() for n in self.tail_names}
        hidden = torch.func.functional_call(
            self.encoder, bf, (), {"pixel_values": pixels.bfloat16()}, strict=False
        ).last_hidden_state
        check(hidden.shape[1:] == (261, 1024), "Wrong token shape")
        return self.head(hidden[:, 0, :].float())


def verify_groups(net, opt):
    named = dict(net.named_parameters())
    params = scope(net)
    check(len(params) == 40 and len(net.tail_names) == 38 and sum(p.numel() for p in named.values()) == 304377861,
          "Wrong architecture")
    check(all(p.requires_grad == permitted(n) and p.dtype == (torch.float32 if permitted(n) else torch.bfloat16)
              for n, p in named.items()), "Trainable set or precision mismatch")
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    check(len(ids) == len(set(ids)) and set(ids) == set(map(id, params.values())), "Optimizer coverage")
    for group in opt.param_groups:
        expected = [id(p) for n, p in params.items() if n.startswith("head.") == (group["role"] == "head")
                    and n.endswith(".bias") == (group["weight_decay"] == 0)]
        check(list(map(id, group["params"])) == expected, "Wrong LR or decay scope")
    return {s: sum(p.numel() for n, p in named.items() if n.startswith(s + ".")) for s in PARTS} | {
        "frozen": sum(p.numel() for n, p in named.items() if not permitted(n)),
        "trainable": sum(p.numel() for p in params.values()),
    }


def components(net, cfg, backbone_lr):
    o, s = cfg["optimizer"], cfg["schedule"]
    check(0 < backbone_lr < o["lr"] == 0.001 and s["T_max"] == 29 and s["max_epochs"] == 30, "Rates")
    groups = []
    for role, lr in (("head", o["lr"]), ("backbone", backbone_lr)):
        for bias in (False, True):
            selected = [p for n, p in scope(net).items() if n.startswith("head.") == (role == "head")
                        and n.endswith(".bias") == bias]
            groups.append(dict(role=role, params=selected, lr=lr,
                          weight_decay=o["bias_weight_decay"] if bias else o["weight_decay"]))
    opt = torch.optim.AdamW(groups, betas=tuple(o["betas"]), eps=o["eps"])
    verify_groups(net, opt)
    frozen = tuple(p for p in net.parameters() if not p.requires_grad)
    active = tuple(scope(net).values())

    def gradient_check(optimizer, args, kwargs):
        check(all(p.grad is None for p in frozen) and all(p.grad is not None for p in active), "Gradient scope")
        norms = torch.stack(torch._foreach_norm([p.grad for p in active]))
        check(torch.isfinite(norms).all().item(), "Nonfinite gradients")

    opt.register_step_pre_hook(gradient_check)
    floor = s["eta_min_ratio"]

    def cosine(epoch):
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * epoch / s["T_max"]))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=cosine)
    return opt, scheduler


def losses(cfg):
    weights = torch.tensor(cfg["loss"]["class_weights"], device="cuda", dtype=torch.float32)
    return nn.CrossEntropyLoss(), nn.CrossEntropyLoss(weight=weights)


def tensor_id(p):
    data = p.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def hashes(net):
    return {n: tensor_id(p) for n, p in net.state_dict().items()}


def aggregate(state, trainable=False):
    data = "".join(n + "=" + state[n] + "\n" for n in sorted(state) if permitted(n) == trainable)
    return hashlib.sha256(data.encode()).hexdigest()


def assert_updates(net, opt, steps, versions):
    verify_groups(net, opt)
    check(versions == frozen_versions(net), "Frozen parameter changed")
    check(all(p.grad is None for n, p in net.named_parameters() if not permitted(n)), "Gradient leak")
    check(set(opt.state) == set(scope(net).values()), "Unexpected optimizer state")
    for p in scope(net).values():
        state = opt.state[p]
        check(int(state["step"].item()) == steps and state["exp_avg"].dtype == state["exp_avg_sq"].dtype
              == torch.float32, "Wrong update count or Adam precision")


def frozen_versions(net):
    return {n: p._version for n, p in net.named_parameters() if not permitted(n)}


def delta(net):
    return {n: p.detach().cpu().clone() for n, p in scope(net).items()}


def restore(net, state):
    params = scope(net)
    check(set(state) == set(params), "Delta coverage")
    for n, p in params.items():
        w = state[n]
        check(w.shape == p.shape and w.dtype == p.dtype and w.isfinite().all().item(), "Bad tensor " + n)
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(state[n])


def recipe(cfg, rate, counts, protocol):
    c = copy.deepcopy(cfg)
    c.update(experiment=26, name="Full-frame masked partial fine-tuning", reference=REFERENCE,
             learning_rate_selection=protocol)
    c["model"].update(encoder_frozen=False, encoder_mode="eval except blocks 22, 23 and output LayerNorm",
                      encoder_dtype="bfloat16 compute, trainable weights float32", trainable_tensors=40,
                      trainable_parameters=counts["trainable"], trainable_modules=list(PARTS),
                      frozen_parameters=counts["frozen"], use_trained_state=False)
    c["optimizer"].update(backbone_lr=rate, head_lr=c["optimizer"]["lr"], decay_exceptions="all biases")
    c["schedule"].update(implementation="LambdaLR with identical cosine ratio per group",
                         backbone_eta_min=rate * c["schedule"]["eta_min_ratio"], head_eta_min=1e-5)
    c["checkpoint"].update(contents="all unfrozen tensors, optimizer, scheduler, selection and RNG state")
    c["data"]["alternate_evaluation"] = None
    return c
