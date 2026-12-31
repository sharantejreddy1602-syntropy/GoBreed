"""Check the existing GoBreed input pipeline with two loader workers."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))


def run():
    from datetime import datetime, timezone
    import fcntl
    import gc
    import hashlib
    import json
    import os
    import torch
    import time
    import benchmark as b
    from checkpoint import ROOT, local, require
    from gobreed_model import build_model, make_loader
    from shared_gpu import Watch, check_idle
    os.umask(0o077)
    os.nice(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=b.SIZES, default=32)
    size, workers = parser.parse_args().batch_size, 2
    with local(ROOT / ".tmp" / "experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle()
        expected = b.expected_order()
        net = build_model(encoder_dtype=torch.bfloat16)
        check = dict(model=net.info, batch_size=size, workers=workers,
                     split="train", optimizer_steps=0, process_cap=b.PROCESS_CAP)
        with Watch() as guard:
            check["gpu_initial"] = guard.start
            require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Unexpected GPU")
            torch.cuda.set_per_process_memory_fraction(b.PROCESS_CAP, 0)
            net = net.cuda().train()
            saved = [p.detach().clone() for p in net.head.parameters()]
            frozen = [p._version for p in net.encoder.parameters()]
            a, y = next(iter(make_loader("train", size)))
            a, y = a.cuda(), y.cuda()
            for _ in range(b.WARMUP):
                guard.check()
                b.step(net, a, y)
                torch.cuda.synchronize()
            del a, y
            guard.check(poll=True)
            torch.cuda.reset_peak_memory_stats()
            batch_labels = []
            losses = []
            loader = make_loader("train", size, workers=workers)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i, (x, y) in enumerate(loader, 1):
                guard.check()
                batch_labels.append(y)
                losses.append(b.step(net, x.cuda(), y.cuda()))
                if i == 1:
                    torch.cuda.synchronize()
                    first = time.perf_counter()
            torch.cuda.synchronize()
            end = time.perf_counter()
            guard.check(poll=True)
            b.check_gradients(net, losses)
            require(torch.equal(torch.cat(batch_labels), expected), "Sample order changed")
            require(len(batch_labels) == (2957 + size - 1)//size and len(batch_labels[-1]) == (2957 % size or size), "Batch error")
            require(all(torch.equal(p, old) for p,old in zip(net.head.parameters(),saved))
                    and frozen == [p._version for p in net.encoder.parameters()], "Parameters changed")
            check.update(status="PASS", train_images=len(expected), batches=len(batch_labels),
                         last_batch=len(batch_labels[-1]), first_batch_seconds=round(first-t0, 4),
                         full_train_pass_seconds=round(end-t0, 4),
                         pipeline_images_per_second=round(len(expected)/(end-t0), 2),
                         after_first_batch_images_per_second=round((len(expected)-size)/(end-first), 2),
                         peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/b.MIB, 1),
                         peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/b.MIB, 1),
                         monitor_samples=guard.samples, unchanged_parameters=True,
                         competitor_detected=False, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            del net, saved, losses
            gc.collect()
            torch.cuda.empty_cache()
        p = local(ROOT / "Results" / (f"dinov2-reg-loader-{size}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"))
        with p.open("x") as out:
            json.dump(check, out, indent=2)
            out.write("\n")
        print({k:v for k,v in check.items() if k != "model"})
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    run()
