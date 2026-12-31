"""Experiment 21. Verify the loader, or time the approved frozen encoder and five-class head."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checkpoint import ROOT, MODEL_DIR, REVISION, REPOSITORY, require, verify, project_path
from shared_gpu import Watch, check_idle, snapshot

sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import torch
from Training.experiment_21 import input_pipeline as pipeline

SIZES = (16, 32, 64, 128, 256)
SEED = 42
MEMORY_FRACTION = 0.30
LOADER_IMAGES = 1024
MIB = 1024 ** 2


def loader(size):
    return pipeline.make_loader("train", batch_size=size, seed=SEED, workers=0)


def inputs():
    require(pipeline.MODEL == REPOSITORY and pipeline.SIDE == 224, "Incorrect input configuration")
    path = Path(pipeline.__file__).resolve()
    require(hashlib.sha256(path.read_bytes()).hexdigest() ==
            "048c5aeb0108eea8ff5db512628675e875db52f995a3cbc3cde52ba8f3b3f927", "Pipeline changed")
    audit = path.with_name("processed.csv")
    require(hashlib.sha256(audit.read_bytes()).hexdigest() ==
            "07db4746a825c1495659c1fd07a6f525e576db4271ce25c5e0aa2d1cfe2138bb", "Tensor index changed")
    with audit.open(encoding="utf-8-sig", newline="") as f:
        train = {r["tensor_sha256"]: int(r["class_id"]) for r in csv.DictReader(f) if r["split"] == "train"}
    require(len(train) == 2957, "Wrong training set")
    first = []
    checked = []
    for size in SIZES:
        batch = loader(size)
        require(batch.dataset.split == "train" and len(batch.dataset) == len(train), "Split mismatch")
        x, y = next(iter(batch))
        require(tuple(x.shape) == (size, 3, 224, 224) and x.dtype == torch.float32, "Incorrect inputs")
        require(y.shape == (size,) and y.dtype == torch.int64 and torch.isfinite(x).all().item(), "Invalid batch")
        hashes = [hashlib.sha256(a.numpy().astype("<f4", copy=False)).hexdigest() for a in x]
        require(len(set(hashes)) == size and [train[h] for h in hashes] == y.tolist(), "Tensor or label differs")
        require(hashes[:len(first)] == first, "Wrong sample order")
        first = hashes
        checked.append(dict(batch_size=size, batches_per_epoch=len(batch), tensor_label_pairs=size))
        print("Verified first training batch", size, "of", len(batch), "batches", flush=True)
    return dict(split="train", seed=SEED, unique_photos=len(first), checks=checked,
                input_shape=[3, 224, 224], manifest_sha256=pipeline.MANIFEST_SHA256)


def step(encoder, head, x, y):
    head.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            features = encoder(pixel_values=x).last_hidden_state[:, 0, :]
        logits = head(features)
        loss = torch.nn.functional.cross_entropy(logits.float(), y)
    loss.backward()
    return loss.detach()


def sanity(loss, encoder, head):
    require(loss.isfinite().item(), "Non-finite loss")
    require(all(p.grad is not None and p.grad.isfinite().all().item() for p in head.parameters()),
            "Invalid classifier gradients")
    require(all(p.grad is None and not p.requires_grad for p in encoder.parameters()), "Encoder changed")


def measure(size, encoder, head, guard):
    guard.check(poll=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    x, y = next(iter(loader(size)))
    guard.check(poll=True)
    x, y = x.cuda(), y.cuda()
    for _ in range(2):
        guard.check()
        loss = step(encoder, head, x, y)
        torch.cuda.synchronize()
    sanity(loss, encoder, head)
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for _ in range(9):
        guard.check()
        start.record()
        loss = step(encoder, head, x, y)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    sanity(loss, encoder, head)
    del x, y
    millis = statistics.median(samples)
    guard.check(poll=True)
    batches = loader(size)
    require(LOADER_IMAGES % size == 0, "Non-uniform sample count")
    count = 0
    torch.cuda.synchronize()
    then = time.perf_counter()
    for cpu_x, cpu_y in islice(batches, LOADER_IMAGES // size):
        guard.check()
        loss = step(encoder, head, cpu_x.cuda(), cpu_y.cuda())
        count += len(cpu_y)
    torch.cuda.synchronize()
    duration = time.perf_counter() - then
    require(count == LOADER_IMAGES, "Partial timing window")
    sanity(loss, encoder, head)
    guard.check(poll=True)
    return dict(batch_size=size, status="PASS", warmed_gpu_step_ms=round(millis, 3),
                gpu_images_per_second=round(size * 1000 / millis, 2),
                step_ms=[round(n, 3) for n in samples],
                end_to_end_images_per_second=round(count / duration, 2),
                end_to_end_images=count, end_to_end_seconds=round(duration, 4),
                peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/MIB, 1),
                peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/MIB, 1))


def benchmark(report):
    hashes = verify()
    check_idle()
    import transformers
    from transformers import AutoModel
    model, loading = AutoModel.from_pretrained(
        str(MODEL_DIR), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    require(not any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            "Incomplete checkpoint")
    n = sum(p.numel() for p in model.parameters())
    require(model.config.model_type == "dinov3_vit" and model.config.patch_size == 16
            and 840_000_000 <= n < 841_000_000, "Unexpected encoder")
    model.eval().requires_grad_(False)
    report.update(repository=REPOSITORY, revision=REVISION, sha256=hashes, encoder_parameters=n,
                  transformers=transformers.__version__, torch=str(torch.__version__),
                  cuda_runtime=torch.version.cuda, precision="frozen BF16 backbone, FP32 linear head, BF16 autocast",
                  step="CLS token, 5 logits, cross-entropy, classifier backward only",
                  timing="2 warmups, 9 GPU timings on one batch. End-to-end includes loading, transfer and compute.",
                  memory="Peak allocated and reserved by this PyTorch process, including model and inputs",
                  memory_cap_fraction=MEMORY_FRACTION, workers=0, rows=[])
    with Watch() as guard:
        report["gpu_before"] = guard.start
        require(torch.cuda.device_count() == 1 and "Blackwell" in torch.cuda.get_device_name(0),
                "Unexpected device mapping")
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, 0)
        require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
        guard.check(poll=True)
        model.cuda()
        head = torch.nn.Linear(model.config.hidden_size, 5).cuda()
        original = [w.detach().clone() for w in head.parameters()]
        for size in SIZES:
            try:
                row = measure(size, model, head, guard)
            except torch.cuda.OutOfMemoryError:
                report["rows"].append(dict(batch_size=size, status="PROCESS_MEMORY_LIMIT_OR_OOM"))
                report["status"] = "PARTIAL"
                break
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
        guard.check(poll=True)
        require(all(torch.equal(a, b) for a, b in zip(original, head.parameters())), "Classifier changed")
        del model, head, original
        gc.collect()
        torch.cuda.empty_cache()
    report["gpu_at_finish"] = snapshot()
    report["gpu_benchmark_performed"] = bool(report["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run with verified model weights on the idle GPU")
    args = parser.parse_args()
    require(ROOT == Path("/home/user/codex-gpu/projects/GoBreed"), "Use the isolated Blackwell project")
    os.umask(0o077)
    os.nice(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    lockpath = project_path(ROOT / ".tmp" / "experiment21-benchmark.lock")
    with lockpath.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = dict(status="PASS", mode="frozen_gpu_benchmark" if args.run else "input_preflight_only",
                      gpu_benchmark_performed=False, optimizer_updates=0, inputs=inputs())
        if args.run:
            benchmark(report)
        stamp = datetime.now(timezone.utc)
        report["utc"] = stamp.isoformat(timespec="seconds")
        prefix = "benchmark" if args.run else "preflight"
        output = project_path(ROOT/"Results"/("hplus-" + prefix + "-" + stamp.strftime("%Y%m%dT%H%M%S%fZ") + ".json"))
        with output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print("Report", output.name, hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
