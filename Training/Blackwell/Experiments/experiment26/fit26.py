"""Shared epoch loop for the controlled screen and a subsequent full GoBreed 26 fit."""
from pathlib import Path
import gc
import math
import os
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partial26 as p
from partial26 import torch, t, v24, check, sha, now, safe


def same_inputs(row, ref):
    for s in ("train", "val"):
        keys = ("images", "classified", "abstained", "masked", "original", "batches", "last_batch",
                "order_sha256", "view_sha256")
        if s == "train":
            keys += ("draw_sha256", "augmented", "operations")
        for k in keys:
            check(row[s][k] == ref[s][k], "24.a input mismatch " + s + " " + k)
    check(math.isclose(row["lr"], ref["lr"], rel_tol=1e-12), "Head schedule drift")


def save_resume(path, net, opt, sched, selection, cfg, history, train, val, audit):
    # This function is only used for full training. Screens use in-memory deltas.
    payload = dict(config=cfg, epoch=len(history), history=history, parameters=p.delta(net),
                   optimizer=opt.state_dict(), scheduler=sched.state_dict(), selection=vars(selection).copy(),
                   train_rng=train.generator.get_state(), val_rng=val.generator.get_state(),
                   torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                   python_rng=random.getstate(), frozen_sha256=audit["frozen_sha256"])
    t.save_state(path, payload)


def fit(settings, records, guard, audit, directory, *, checkpoints=None):
    """Fresh initialization. A screen stops after its fixed budget and has no persistent weights."""
    screen = checkpoints is None
    safe(directory).mkdir(mode=0o700)
    if not screen:
        safe(checkpoints).mkdir(mode=0o700)
    t.emit(directory / "settings.json", settings)
    plan = settings["learning_rate_selection"]
    rate = settings["optimizer"]["backbone_lr"]
    head_rate = settings["optimizer"]["head_lr"]
    limit = plan["epochs_per_rate"] if screen else settings["schedule"]["max_epochs"]
    check(rate in plan["rates"] and head_rate == plan["head_rate"], "Unregistered rates")
    classes = settings["data"]["classes"]
    reference = v24.js(p.REF / "epochs.json")
    gc.collect()
    torch.cuda.empty_cache()
    p.seed_all()
    train, val = p.loaders(records)
    net = p.PartialClassifier().cuda()
    opt, sched = p.components(net, settings, rate)
    plain, objective = p.losses(settings)
    initial = p.hashes(net)
    versions = p.frozen_versions(net)
    check(p.aggregate(initial) == audit["frozen_sha256"] and
          p.aggregate(initial, True) == audit["initial_trainable_sha256"] and
          t.head_id(net.head) == t.HEAD_HASH and p.verify_groups(net, opt) == audit["counts"], "Initial weights")
    print(now(), f"start rate={rate:g} head={head_rate:g} epochs={limit} screen={screen}", flush=True)
    history = []
    selection = p.settings.Selection(settings)
    best = None
    for epoch in range(1, limit + 1):
        guard.check(poll=True)
        torch.cuda.reset_peak_memory_stats()
        head, head_bias, backbone, backbone_bias = [g["lr"] for g in opt.param_groups]
        check(head == head_bias and backbone == backbone_bias
              and math.isclose(backbone / head, rate / head_rate, rel_tol=1e-12), "Group scheduling")
        train.dataset.epoch = epoch
        tr, _ = t.epoch_pass(net, train, "train", plain, opt, guard, classes, objective)
        train_peak = torch.cuda.max_memory_allocated() / 2**20
        train_reserved = torch.cuda.max_memory_reserved() / 2**20
        p.assert_updates(net, opt, 92*epoch, versions)
        active_versions = [w._version for w in p.scope(net).values()]
        va, z = t.epoch_pass(net, val, "val", plain, opt, guard, classes)
        check(active_versions == [w._version for w in p.scope(net).values()] and
              versions == p.frozen_versions(net) and not any(m.training for m in net.modules()), "Validation changed model")
        save, stop = selection.update(epoch, va["macro_f1"], va["loss"])
        row = dict(epoch=epoch, lr=head, backbone_lr=backbone, train=tr, val=va, updates=92*epoch, improved=save,
                   best_epoch=selection.best_epoch, patience=epoch-selection.improved_at, stop=stop, completed_utc=now(),
                   peak_mib=train_peak, reserved_mib=train_reserved)
        if epoch <= len(reference):
            same_inputs(row, reference[epoch-1])
        history.append(row)
        if save:
            best = t.tensor_bytes(p.delta(net))
            best_logits = z.clone()
        if screen:
            epoch_dir = safe(directory / f"epoch-{epoch:02d}")
            epoch_dir.mkdir(mode=0o700)
            t.validation_files(epoch_dir, val.dataset, z, classes)
        if epoch < settings["schedule"]["max_epochs"] and not stop:
            sched.step()
        if not screen:
            if save:
                save_resume(checkpoints / "best.pt", net, opt, sched, selection, settings, history, train, val, audit)
            save_resume(checkpoints / "last.pt", net, opt, sched, selection, settings, history, train, val, audit)
        t.log_history(directory, history, classes)
        print(now(), f"rate={rate:g} ep={epoch:02d} loss={va['loss']:.5f} correct={va['correct']}/605 "
              f"F1={va['macro_f1']:.5f} train={tr['seconds']:.2f}s val={va['seconds']:.2f}s "
              f"peak={train_peak:.1f}MiB", flush=True)
        if stop:
            break
    check(not screen or len(history) == limit, "Incomplete trial")
    final = p.hashes(net)
    changed = {n for n in initial if initial[n] != final[n]}
    check(changed == set(p.scope(net)) and p.aggregate(final) == p.aggregate(initial), "Update audit failed")
    from safetensors.torch import load
    if not screen:
        t.atomic(checkpoints / "best_delta.safetensors", best)
        best = (checkpoints / "best_delta.safetensors").read_bytes()
    p.restore(net, load(best))
    replay, restored_logits = t.epoch_pass(net, val, "val", plain, opt, guard, classes)
    check(torch.equal(best_logits, restored_logits), "Reloaded logits differ")
    ref = history[selection.best_epoch-1]["val"]
    for key in ("macro_f1", "accuracy", "loss", "confusion_matrix"):
        check(replay[key] == ref[key], "Replay " + key)
    check(p.aggregate(p.hashes(net)) == p.aggregate(initial), "Frozen weights changed on restore")
    groups = t.validation_files(directory, val.dataset, restored_logits, classes)
    guard.check(poll=True)
    verified = dict(status="PASS", stage="screen" if screen else "full", backbone_lr=rate,
                    epochs=len(history), updates=history[-1]["updates"], best_epoch=selection.best_epoch,
                    best_validation=ref, validation_groups=groups, best_replayed=True,
                    initial_head_sha256=t.HEAD_HASH, initial_trainable_sha256=p.aggregate(initial, True),
                    frozen_sha256=p.aggregate(initial), final_frozen_sha256=p.aggregate(final),
                    final_trainable_sha256=p.aggregate(final, True), changed_tensors=len(changed),
                    trainable_tensors=len(p.scope(net)), reference_epochs_checked=min(len(history),len(reference)),
                    delta_sha256=p.hashlib.sha256(best).hexdigest(), test_images_used=0,
                    peak_mib=max(r["peak_mib"] for r in history), reserved_mib=max(r["reserved_mib"] for r in history))
    t.emit(directory / "verified.json", verified)
    print(now(), f"verified rate={rate:g} best_epoch={selection.best_epoch} replay=exact", flush=True)
    return history, verified
