"""Update audit and matched warmed-up on-device benchmark on one real training batch."""
import fcntl
import gc
import os
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partial26 as p
from partial26 import HERE, ROOT, torch, t, v24, check, now, safe, sha

RUN = "experiment26-pilot-s42-20261230T185850Z"
OUT = safe(ROOT / "Results" / RUN)
PLAN = v24.js(HERE / "screen26.json")
BENCH = PLAN["benchmark"]


def guarded(main):
    os.umask(0o077)
    os.nice(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    with safe(ROOT / ".tmp/experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with t.Watch() as guard:
            check(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "BF16 GPU")
            torch.cuda.set_per_process_memory_fraction(.25, 0)
            print(now(), "Input and source checks", flush=True)
            cfg, records = p.inputs()
            guard.check(poll=True)
            main(cfg, records, guard)
            guard.check(poll=True)


def batch(records):
    train, _ = p.loaders(records)
    for x, y, valid, idx, mask, flags in train:
        if valid.all().item() and len(y) == BENCH["batch_size"] and mask.all().item():
            return x.cuda(), y.cuda(), idx.tolist()
    raise RuntimeError("No complete training batch")


def update(net, opt, objective, x, y):
    opt.zero_grad(set_to_none=True)
    logits = net(x)
    loss = objective(logits, y)
    loss.backward()
    check(loss.isfinite().item() and all(w.grad.isfinite().all().item() for w in net.head.parameters()), "loss")
    opt.step()
    return logits.detach()


def verify(cfg, x, y, objective, guard):
    p.seed_all()
    net = p.PartialClassifier().cuda().train()
    opt, sch = p.components(net, cfg, BENCH["backbone_lr"])
    counts = p.verify_groups(net, opt)
    check(all(m.training == (not n or n in p.PARTS or p.permitted(n)) for n, m in net.named_modules()), "module mode")
    initial = p.hashes(net)
    frozen = p.frozen_versions(net)
    guard.check(poll=True)
    logits = update(net, opt, objective, x, y)
    p.assert_updates(net, opt, 1, frozen)
    final = p.hashes(net)
    names = {n for n in initial if initial[n] != final[n]}
    check(names == set(p.scope(net)), "Unexpected tensor changes " + str(names ^ set(p.scope(net))))
    rows = []
    for n, w in net.named_parameters():
        changed = n in names
        grad = None if w.grad is None else w.grad.norm().item()
        check((changed and grad is not None and grad > 0) or (not changed and grad is None), "gradient " + n)
        rows.append(dict(name=n, size=w.numel(), dtype=str(w.dtype), trainable=w.requires_grad,
                         gradient_l2=grad, updated=changed, before=initial[n], after=final[n]))
    t.csv_out(OUT / "weights.csv", rows)
    # Round-trip all updated weights after a second step. Validate training and eval modes.
    state = t.tensor_bytes(p.delta(net))
    net.eval()
    with torch.no_grad():
        expected = net(x)
    net.train()
    update(net, opt, objective, x, y)
    p.assert_updates(net, opt, 2, frozen)
    from safetensors.torch import load
    p.restore(net, load(state))
    net.eval()
    check(not any(m.training for m in net.modules()), "Eval mode")
    with torch.no_grad():
        check(torch.equal(net(x), expected) and p.hashes(net) == final, "Weights replay")
    audit = dict(status="PASS", counts=counts, updated_tensors=len(names), unchanged_tensors=len(initial)-len(names),
                 allowlist=list(p.PARTS), frozen_sha256=p.aggregate(initial),
                 initial_trainable_sha256=p.aggregate(initial, True), initial_head_sha256=t.HEAD_HASH,
                 updated_sha256=p.aggregate(final, True), exact_restore=True, exact_gradient_scope=True,
                 tensors=len(rows), audit_sha256=sha(OUT / "weights.csv"), test_images_used=0)
    t.emit(OUT / "updates.json", audit)
    print(now(), "Update verification", counts, "changed", len(names), "frozen", len(initial)-len(names), flush=True)
    return logits


def timed(partial, cfg, x, y, objective, expected, guard):
    p.seed_all()
    if partial:
        net = p.PartialClassifier().cuda().train()
        opt, _ = p.components(net, cfg, BENCH["backbone_lr"])
    else:
        net = t.build_model(encoder_dtype=torch.bfloat16, seed=42).cuda().train()
        _, opt, _ = t.settings.make_components(net, t.settings.load_config())
    guard.check(poll=True)
    for i in range(BENCH["warmup_steps"]):
        guard.check()
        scores = update(net, opt, objective, x, y)
        if i == 0:
            check(torch.equal(scores, expected), "Initial predictions differ from frozen 24.a")
    del scores
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(BENCH["measured_steps"]):
        guard.check()
        start = time.perf_counter()
        update(net, opt, objective, x, y)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    guard.check(poll=True)
    elapsed = sum(times)
    result = dict(batch_size=len(y), images_per_second=len(y)*len(times)/elapsed,
                  mean_ms=statistics.mean(times)*1000, median_ms=statistics.median(times)*1000,
                  peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20, step_seconds=times)
    print(now(), "partial" if partial else "frozen", {k:round(v,3) for k,v in result.items() if k!="step_seconds"}, flush=True)
    return result


def main(cfg, records, guard):
    check(not (OUT / "benchmark.json").exists(), "Benchmark already completed")
    t.emit(OUT / "protocol.json", PLAN)
    x, y, idx = batch(records)
    _, objective = p.losses(cfg)
    logits = verify(cfg, x, y, objective, guard)
    results = {}
    for partial in (False, True):
        gc.collect()
        torch.cuda.empty_cache()
        results["partial" if partial else "frozen"] = timed(partial, cfg, x, y, objective, logits, guard)
    guard.check(poll=True)
    t.emit(OUT / "benchmark.json", dict(status="PASS", run=RUN, finished=now(), gpu=guard.start, checks=guard.samples,
           initial_logits_bit_exact=True, settings=BENCH, train_indices=idx, torch=str(torch.__version__),
           cuda=torch.version.cuda, transformers=t.transformers.__version__, gpu_limit_fraction=.25,
           scope="On-device masked augmented batch, weighted loss, backward, safety checks and AdamW. Excludes loader.",
           code={f:sha(HERE/f) for f in ("partial26.py","bench26.py","screen26.json")},
           test_images_used=0, **results))
    print(now(), "BENCHMARK PASS", flush=True)


if __name__ == "__main__":
    guarded(main)
