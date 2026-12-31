"""Time Experiment 21 without optimizing, evaluating test data, or modifying model parameters."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checkpoint import ROOT, MODEL, local, require
from shared_gpu import Watch, snapshot, check_idle
from gobreed_model import build_model, make_loader, smoke_test, SEED, source, CLASSES
import torch
import transformers

SIZES = (16, 32, 64, 128, 256)
WARMUP = 3
REPEATS = 15
PROCESS_CAP = 0.25
MIB = 1024 ** 2


def step(net, x, y):
    net.head.zero_grad(set_to_none=True)
    scores = net(x)
    loss = torch.nn.functional.cross_entropy(scores, y)
    loss.backward()
    return loss.detach()


def check_gradients(net, losses):
    require(torch.isfinite(torch.stack(losses)).all().item(), "Nonfinite loss")
    require(all(p.grad is None and not p.requires_grad for p in net.encoder.parameters()),
            "Unfrozen encoder")
    require(all(p.grad is not None and p.grad.isfinite().all().item() for p in net.head.parameters()),
            "Invalid head gradient")


def profile(net, guard, size, expected, workers):
    guard.check(poll=True)
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # GPU timing uses one real batch after decoding. Both passes use the same seed.
    a, b = next(iter(make_loader("train", size, seed=SEED, workers=0)))
    require(a.shape == (size, 3, 224, 224) and b.shape == (size,), "Unexpected batch")
    guard.check(poll=True)
    a, b = a.cuda(), b.cuda()
    warm_losses = []
    for _ in range(WARMUP):
        guard.check()
        warm_losses.append(step(net, a, b))
        torch.cuda.synchronize()
    check_gradients(net, warm_losses)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times, losses = [], []
    for _ in range(REPEATS):
        guard.check()
        start.record()
        losses.append(step(net, a, b))
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    check_gradients(net, losses)
    del a, b, warm_losses, losses
    median = statistics.median(times)
    require(0 < median < 5000, "Invalid CUDA event timing")
    guard.check(poll=True)
    # End-to-end timer includes iterator startup, decoding, transforms, device copy,
    # the frozen forward pass, five logits, loss, and head backward for the entire split.
    loader = make_loader("train", size, seed=SEED, workers=workers)
    require(len(loader.dataset) == 2957 and loader.dataset.split == "train", "Wrong dataset")
    labels, losses = [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, y in loader:
        guard.check()
        labels.append(y)
        losses.append(step(net, x.cuda(), y.cuda()))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    guard.check(poll=True)
    check_gradients(net, losses)
    actual = torch.cat(labels)
    require(torch.equal(actual, expected), "Unexpected input order or labels")
    require(len(losses) == math.ceil(2957/size) and len(labels[-1]) == (2957 % size or size),
            "Last batch or count changed")
    return {
        "batch_size": size, "peak_allocated_MiB": round(torch.cuda.max_memory_allocated()/MIB, 1),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved()/MIB, 1),
        "gpu_median_ms_per_batch": round(median, 3), "gpu_images_per_second": round(size*1000/median, 2),
        "pipeline_images_per_second": round(len(actual)/seconds, 2),
        "full_train_pass_seconds": round(seconds, 3), "batches": len(losses), "last_batch": len(labels[-1]),
        "train_images": len(actual), "gpu_samples_ms": [round(ms, 4) for ms in times],
        "gpu_p25_p75_ms": [round(statistics.quantiles(times, n=4, method="inclusive")[i], 3) for i in (0,2)],
    }


def expected_order():
    # Generate the reference permutation on a label-only dataset in memory.
    ds = source.GoBreedDataset("train")
    require(len({row["sha256"] for row in ds.rows}) == 2957, "Non-unique training set")
    dl = torch.utils.data.DataLoader(torch.arange(len(ds)), batch_size=32, shuffle=True,
                                    generator=torch.Generator().manual_seed(SEED))
    order = torch.cat(list(dl))
    require(len(order) == len(ds) == order.unique().numel(), "Order mismatch")
    return torch.tensor(ds.targets, dtype=torch.long)[order]


def record(check):
    now = datetime.now(timezone.utc)
    check["finished_utc"] = now.isoformat(timespec="seconds")
    base = "dinov2-reg-large-" + now.strftime("%Y%m%dT%H%M%S%fZ")
    directory = local(ROOT / "Results" / base)
    directory.mkdir(mode=0o700)
    with (directory / "benchmark.json").open("x") as out:
        json.dump(check, out, indent=2)
        out.write("\n")
    if check["rows"]:
        keys = [k for k, v in check["rows"][0].items() if not isinstance(v, list)]
        with (directory / "metrics.csv").open("x", newline="") as out:
            w = csv.DictWriter(out, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(check["rows"])
    print("RESULT_DIRECTORY", directory.name, flush=True)
    for path in sorted(directory.iterdir()):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


def execute():
    check_idle()
    print("Verifying pretrained weights, input hashes and class mapping...", flush=True)
    expected = expected_order()
    net = build_model(encoder_dtype=torch.bfloat16)
    check = dict(started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 status="INCOMPLETE", model=net.info, torch=str(torch.__version__),
                 transformers=transformers.__version__, cuda_runtime=torch.version.cuda,
                 split="train", validation_or_test_used=False, optimizer_steps=0,
                 loader_workers=0, cpu_threads=torch.get_num_threads(), warmups=WARMUP,
                 gpu_timing_repetitions=REPEATS, memory_cap_fraction=PROCESS_CAP,
                 gpu_timer="CUDA events, median. Real training batch preloaded to GPU.",
                 wall_timer="One complete shuffled training pass including decode, normalization, transfer and compute.",
                 workload="BF16 frozen encoder, FP32 classifier, cross entropy and classifier backward. No optimizer.",
                 memory="Peak PyTorch process memory including model and inputs. MiB = 2^20 bytes.",
                 code={n: hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in
                       ("checkpoint.py", "gobreed_model.py", "shared_gpu.py", "benchmark.py")},
                 rows=[])
    with Watch() as guard:
        check["gpu_initial"] = guard.start
        require(torch.cuda.device_count() == 1 and "Blackwell" in torch.cuda.get_device_name(),
                "Unexpected CUDA device")
        torch.cuda.set_per_process_memory_fraction(PROCESS_CAP, 0)
        require(torch.cuda.is_bf16_supported(), "BF16 unsupported")
        guard.check(poll=True)
        net = net.to("cuda")
        net.train()
        before = [p.detach().clone() for p in net.head.parameters()]
        original_versions = [p._version for p in net.encoder.parameters()]
        check["gpu_smoke"] = smoke_test(net, "cuda")
        print("GPU forward and backward tests passed", check["gpu_smoke"], flush=True)
        for size in SIZES:
            guard.check(poll=True)
            print("Running batch size", size, flush=True)
            try:
                row = profile(net, guard, size, expected, check["loader_workers"])
            except torch.cuda.OutOfMemoryError:
                check["status"] = "MEMORY_LIMIT"
                check["first_unavailable_batch_size"] = size
                break
            check["rows"].append(row)
            print({k:v for k,v in row.items() if not isinstance(v,list)}, flush=True)
        guard.check(poll=True)
        require(all(torch.equal(p, q) for p, q in zip(before, net.head.parameters())),
                "Head parameters changed")
        require(original_versions == [p._version for p in net.encoder.parameters()],
                "Encoder parameters changed")
        check["unchanged_parameters"] = True
        check["competitor_detected"] = False
        check["monitor_samples"] = guard.samples
        if len(check["rows"]) == len(SIZES):
            check["status"] = "PASS"
        del net, before
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        check["end_allocated_bytes"] = torch.cuda.memory_allocated()
    record(check)
    require(check["status"] == "PASS", "Did not complete every size")


if __name__ == "__main__":
    require(ROOT == Path("/home/user/codex-gpu/projects/GoBreed"), "Use the isolated Blackwell project")
    os.umask(0o077)
    os.nice(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with local(ROOT / ".tmp" / "experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()
