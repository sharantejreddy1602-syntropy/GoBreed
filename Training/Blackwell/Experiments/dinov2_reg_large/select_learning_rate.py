"""Screen three learning rates for GoBreed 21. Results are tuning metrics only."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))


def run_screen():
    import copy
    import csv
    import datetime
    import fcntl
    import hashlib
    import json
    import statistics
    import time

    os.umask(0o077)
    os.nice(10)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from checkpoint import ROOT, local
    from shared_gpu import Watch, check_idle, snapshot
    from gobreed_model import build_model, source
    import experiment21_settings as recipe
    from experiment21_settings import check
    import torch
    from sklearn.metrics import f1_score

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    cfg = recipe.read(recipe.PROTOCOL)
    rule = cfg["learning_rate_selection"]
    seed = cfg["seed"]
    size = cfg["loader"]["batch_size"]
    names = cfg["data"]["classes"]
    split_sizes = {"train": 2957, "val": 634}
    digest = lambda b: hashlib.sha256(b).hexdigest()
    stamp = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    def head_hash(module):
        return digest(b"".join(p.detach().cpu().contiguous().numpy().tobytes() for p in module.parameters()))

    def extract(net, loader, split, guard, audit):
        ds = loader.dataset
        check(split in split_sizes and ds.split == split and len(ds) == split_sizes[split], "Invalid partition")
        # Canonical order is restored from image checksums before shuffling for each trial.
        positions = {audit[r["sha256"]]["tensor_sha256"]: i for i, r in enumerate(ds.rows)}
        check(len(positions) == len(ds) and all(r["split"] == split for r in ds.rows), "Bad image index")
        visited = set()
        features = torch.empty((len(ds), 1024), dtype=torch.float32)
        labels = torch.tensor(ds.targets, dtype=torch.long)
        order = []
        for pixels, y in loader:
            guard.check()
            ids = [positions[digest(im.numpy().astype("<f4", copy=False))] for im in pixels]
            check(not visited.intersection(ids) and len(set(ids)) == len(ids), "Duplicate photo")
            check(torch.equal(labels[ids], y), "Label mismatch")
            visited.update(ids)
            order.extend(ids)
            features[ids] = net.features(pixels.cuda()).cpu()
        check(len(visited) == len(ds) and features.isfinite().all().item(), "Incomplete features")
        if split == "val":
            check(order == list(range(len(ds))), "Validation order changed")
        print("Verified frozen features", split, len(visited), list(features.shape), flush=True)
        return features.cuda(), labels.cuda(), order

    def scores(head, loss_fn, data):
        x, y, _ = data
        with torch.no_grad():
            logits = torch.cat([head(z) for z in x.split(size)])
            loss = float(loss_fn(logits, y))
            predicted = logits.argmax(dim=1)
            truth = y.cpu()
            pred = predicted.cpu()
        cm = torch.bincount(5*truth+pred, minlength=25).reshape(5,5)
        tp = cm.diag().double()
        f1 = 2*tp / (cm.sum(0) + cm.sum(1)).clamp(min=1)
        recall = tp / cm.sum(1).clamp(min=1)
        macro = float(f1.mean())
        check(abs(macro - f1_score(truth.numpy(), pred.numpy(), labels=list(range(5)),
                                   average="macro", zero_division=0)) < 1e-10, "F1 mismatch")
        return dict(val_macro_f1=macro, val_accuracy=float(tp.sum()/len(truth)), val_loss=loss,
                    per_breed_recall=dict(zip(names, recall.tolist())), per_breed_f1=dict(zip(names, f1.tolist())),
                    confusion_matrix=cm.tolist())

    def trial(net, lr, train, val, orders, guard):
        c = recipe.candidate(cfg, lr)
        head = copy.deepcopy(net.head).train()
        init_hash = head_hash(head)
        loss_fn, opt, scheduler = recipe.head_components(head, c)
        x, y, _ = train
        history = []
        for epoch, order in enumerate(orders, 1):
            guard.check()
            head.train()
            total = torch.zeros((), device="cuda")
            steps = 0
            current_lr = opt.param_groups[0]["lr"]
            for ix in order.split(size):
                guard.check()
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(head(x.index_select(0, ix)), y.index_select(0, ix))
                loss.backward()
                opt.step()
                total += loss.detach() * len(ix)
                steps += 1
            check(steps == c["loader"]["updates_per_epoch"] and total.isfinite().item(), "Trial failed")
            head.eval()
            metrics = scores(head, loss_fn, val)
            history.append(dict(epoch=epoch, lr=current_lr, updates=steps, train_loss=total.item()/len(y), **metrics))
            scheduler.step()
        check(init_hash != head_hash(head), "Trial head stayed unchanged")
        window = [row for row in history if row["epoch"] in rule["mean_val_macro_f1_epochs"]]
        result = dict(starting_lr=lr, initial_head_sha256=init_hash, history=history,
                      mean_val_macro_f1=statistics.mean(row["val_macro_f1"] for row in window),
                      mean_val_loss=statistics.mean(row["val_loss"] for row in window),
                      peak_val_macro_f1=max(row["val_macro_f1"] for row in history))
        print("Trial", lr, "mean validation macro F1", round(result["mean_val_macro_f1"],6),
              "mean validation loss", round(result["mean_val_loss"],6), flush=True)
        return result

    with local(ROOT/".tmp"/"experiment21-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle()
        with Path(source.__file__).with_name("processed.csv").open(encoding="utf-8-sig", newline="") as f:
            audit = {r["source_sha256"]: r for r in csv.DictReader(f) if r["split"] in split_sizes}
        check(len(audit) == 3591, "Unexpected training or validation count")
        start = stamp()
        net = build_model(encoder_dtype=torch.bfloat16, seed=seed)
        recipe.make_components(net, recipe.candidate(cfg, rule["rates"][0]))
        a, b = recipe.loaders(cfg)
        check(len(a)==93 and len(b)==20, "Bad batch counts")
        check({r["animal_id"] for r in a.dataset.rows}.isdisjoint(r["animal_id"] for r in b.dataset.rows),
              "Animal identifiers cross splits")
        for key in ["split_group", "keep_together", "sha256"]:
            check({r[key] for r in a.dataset.rows if r[key]}.isdisjoint(r[key] for r in b.dataset.rows if r[key]),
                  "Split overlap " + key)
        idx = torch.utils.data.DataLoader(torch.arange(len(a.dataset)), batch_size=size, shuffle=True,
                                           generator=torch.Generator().manual_seed(seed), drop_last=False)
        permutations = [torch.cat(list(idx)) for _ in range(rule["epochs_per_rate"])]
        check(all(len(order)==2957 and order.unique().numel()==2957 for order in permutations), "Bad order")
        with Watch() as guard:
            check(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), "Wrong GPU")
            torch.cuda.set_per_process_memory_fraction(0.25,0)
            guard.check(poll=True)
            net = net.cuda().eval()
            original = head_hash(net.head)
            versions = [p._version for p in net.encoder.parameters()]
            train = extract(net, a, "train", guard, audit)
            check(train[2] == permutations[0].tolist(), "Seeded input order mismatch")
            val = extract(net, b, "val", guard, audit)
            guard.check(poll=True)
            orders = [z.cuda() for z in permutations]
            trials = [trial(net, lr, train, val, orders, guard) for lr in rule["rates"]]
            guard.check(poll=True)
            check(all(r["initial_head_sha256"]==original for r in trials), "Different initial weights")
            check(original==head_hash(net.head) and versions==[p._version for p in net.encoder.parameters()]
                  and all(p.grad is None for p in net.parameters()), "Base model changed")
            selected = min(trials, key=lambda t:(-t["mean_val_macro_f1"], t["mean_val_loss"], t["starting_lr"]))
            final = recipe.candidate(cfg, selected["starting_lr"])
            metrics = dict(status="PASS", experiment=21, purpose="learning rate selection", started_utc=start,
                           completed_utc=stamp(), inputs=split_sizes, seed=seed, protocol_sha256=digest(recipe.PROTOCOL.read_bytes()),
                           sources={p.name:digest(p.read_bytes()) for p in [Path(__file__), Path(recipe.__file__)]},
                           model=net.info, torch_version=str(torch.__version__), gpu=guard.start,
                           monitor_checks=guard.samples, peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,2),
                           epoch_order_hashes=[digest(z.numpy().tobytes()) for z in permutations],
                           initial_head_sha256=original, model_unchanged=True, saved_trial_heads=0, test_images_used=0,
                           official_training_started=False, selected_lr=selected["starting_lr"], trials=trials)
            del net, train, val, orders
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        dest = local(ROOT/"Results"/("experiment21-lr-"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
        dest.mkdir(mode=0o700)
        for name,data in (("screen.json", metrics),("experiment21.json", final)):
            with (dest/name).open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
        with (dest/"history.csv").open("x", newline="") as f:
            out = csv.writer(f)
            columns = ["epoch","lr","updates","train_loss","val_loss","val_macro_f1","val_accuracy"]
            out.writerow(["starting_lr"]+columns+["recall_"+label for label in names])
            for r in trials:
                for row in r["history"]:
                    out.writerow([r["starting_lr"]]+[row[k] for k in columns]+[row["per_breed_recall"][k] for k in names])
        print("Selected", selected["starting_lr"], "results", dest.name)
        for path in sorted(dest.iterdir()):
            print(path.name, digest(path.read_bytes()))


if __name__ == "__main__":
    run_screen()
