"""GoBreed Experiment 21. Frozen DINOv2 Large with registers on audited, full-frame photos."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checkpoint import ROOT, REPO, REVISION, MODEL, local, require, verify

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="0")
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from transformers import AutoModel
from Training.working import input_pipeline as source

CLASSES = ("Bargur", "Gir", "Hallikar", "Ongole", "Tharparkar")
SEED = 42
WIDTH = 1024
PIPELINE_SHA = "4988845c898e0616b8ca2f1abc54e92155845e16dada21940bf0dba0204548b0"
AUDIT_SHA = "6392b558505e083cbf2df855c6b7b6325cd69258b516985d6bde8659a702142a"


def validate_pipeline():
    path = Path(source.__file__).resolve()
    require(path == ROOT / "Preprocessing/working/input_pipeline.py", "Unexpected input code")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == PIPELINE_SHA, "Input code changed")
    require(hashlib.sha256(path.with_name("processed.csv").read_bytes()).hexdigest() == AUDIT_SHA,
            "Preprocessing results changed")
    require(source.DEFAULT_SPLIT.resolve() == ROOT / "Dataset/Working Split", "Unexpected dataset")
    require(source.SIDE == 224 and source.CLASSES == CLASSES and source.SPLITS == {"train": 2928, "val": 605, "test": 631},
            "Wrong class order, input size or data snapshot")
    require(len(source.ROTATIONS) == 135, "Orientation table mismatch")
    processor = json.loads(local(MODEL/"preprocessor_config.json").read_bytes())
    require(tuple(processor["image_mean"]) == source.MEAN and tuple(processor["image_std"]) == source.STD,
            "Input normalization mismatch")
    require(processor["crop_size"] == {"height": 224, "width": 224}, "Unexpected input size")


def make_loader(split, batch_size=32, *, seed=SEED, workers=0):
    """Reuse the audited loader. It already handles geometry and normalization."""
    return source.make_loader(split, batch_size=batch_size, seed=seed, workers=workers)


class BreedClassifier(nn.Module):
    """The frozen encoder always stays in evaluation mode, including during head training."""
    def __init__(self, encoder, seed):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Linear(WIDTH, len(CLASSES), dtype=torch.float32)

    def train(self, mode=True):
        if not isinstance(mode, bool):
            raise ValueError("Expected bool for training mode")
        self.training = mode
        self.head.train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def features(self, pixels):
        if pixels.ndim != 4 or pixels.shape[1:] != (3, 224, 224):
            raise ValueError("Expected normalized NCHW RGB, 224 x 224")
        # Only token 0 is CLS. The four registers and 256 image patches are excluded.
        h = self.encoder(pixel_values=pixels.to(dtype=self.encoder.dtype)).last_hidden_state
        require(tuple(h.shape[1:]) == (261, WIDTH), "Wrong encoder output")
        return h[:, 0, :].to(dtype=self.head.weight.dtype)

    def forward(self, pixels):
        return self.head(self.features(pixels))


def build_model(device="cpu", *, encoder_dtype=torch.float32, seed=SEED):
    hashes = verify()
    validate_pipeline()
    encoder, loaded = AutoModel.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=False, use_safetensors=True, use_kernels=False,
        dtype=encoder_dtype, attn_implementation="sdpa", output_loading_info=True)
    require(not encoder.use_kernels, "Expected offline native PyTorch operations")
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        require(not loaded.get(key), "Weights failed to load completely: " + key)
    require(encoder.config.hidden_size == WIDTH and encoder.config.num_register_tokens == 4,
            "Incorrect DINOv2 architecture")
    model = BreedClassifier(encoder, seed)
    frozen = sum(p.numel() for p in model.encoder.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require((frozen, trainable) == (304372736, 5125), "Incorrect parameters")
    model.info = dict(repo=REPO, revision=REVISION, sha256=hashes, feature_dim=WIDTH,
                      feature="CLS", class_order=list(CLASSES), model_class=type(encoder).__name__,
                      encoder_parameters=frozen, trainable_head_parameters=trainable, seed=seed,
                      encoder_dtype=str(encoder.dtype), classifier_dtype=str(model.head.weight.dtype),
                      attention=encoder.config._attn_implementation, load_issues=0,
                      pipeline_sha256=PIPELINE_SHA, manifest_sha256=source.MANIFEST_SHA256,
                      preprocessing="GoBreed 224x224 padded full frame, normalized once, no augmentation")
    return model.to(device)


def smoke_test(model, device):
    import csv
    dataset = source.GoBreedDataset("train")
    ids = [dataset.targets.index(c) for c in range(len(CLASSES))]
    rotated = next(i for i, row in enumerate(dataset.rows) if row["sha256"] in source.ROTATIONS)
    if rotated not in ids:
        ids.append(rotated)
    with Path(source.__file__).with_name("processed.csv").open(encoding="utf-8-sig", newline="") as f:
        audit = {row["source_sha256"]: row for row in csv.DictReader(f) if row["split"] == "train"}
    samples = [dataset[i] for i in ids]
    for i, (x, y) in zip(ids, samples):
        row = audit[dataset.rows[i]["sha256"]]
        require(hashlib.sha256(x.numpy().astype("<f4", copy=False)).hexdigest() == row["tensor_sha256"]
                and y == int(row["class_id"]), "Input or class changed")
    pixels = torch.stack([x for x, _ in samples]).to(device)
    labels = torch.tensor([y for _, y in samples], dtype=torch.long, device=device)
    model.train()
    require(not model.encoder.training and model.head.training, "Mode mismatch")
    model.zero_grad(set_to_none=True)
    features = model.features(pixels)
    require(features.shape == (len(ids), WIDTH) and features.isfinite().all().item()
            and features.std(dim=0).mean().item() > 0, "Invalid features")
    logits = model.head(features)
    require(logits.shape == (len(ids), 5) and logits.isfinite().all().item(), "Invalid predictions")
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    require(loss.isfinite().item() and all(p.grad is not None and p.grad.isfinite().all().item()
            and p.grad.norm().item() > 0 for p in model.head.parameters()), "Invalid gradients")
    require(all(not p.requires_grad and p.grad is None for p in model.encoder.parameters()),
            "Backbone gradients found")
    model.zero_grad(set_to_none=True)
    return dict(device=str(device), split="train", verified_input_tensors=len(ids), breeds=5,
                includes_rotated_sample=True, input=list(pixels.shape), cls=list(features.shape),
                logits=list(logits.shape), finite_nonzero_head_gradients=True, encoder_gradients=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    net = build_model()
    result = smoke_test(net, "cpu")
    print(json.dumps(dict(model=net.info, integration=result, optimizer_steps=0)))
