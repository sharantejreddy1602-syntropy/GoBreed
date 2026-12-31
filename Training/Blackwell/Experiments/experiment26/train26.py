"""Full Experiment 26 entry point. Default action checks the selected recipe on CPU."""
import argparse
import math
from pathlib import Path
import re
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partial26 as p
from partial26 import ROOT, HERE, torch, t, safe, check, sha, v24
from fit26 import fit
from bench26 import OUT, RUN, PLAN, guarded


def checked_recipe(reference):
    summary = v24.js(OUT / "finished.json")
    audit = v24.js(OUT / "updates.json")
    start = v24.js(OUT / "start.json")
    check(summary["status"] == audit["status"] == "PASS" and summary["run"] == RUN and
          summary["steps"] == 2760 and summary["test_images_used"] == 0, "Screen incomplete")
    check(sha(OUT / "selected.json") == summary["settings_sha256"] and
          sha(OUT / "updates.json") == start["audit_sha256"], "Settings changed")
    for name, checksum in start["code"].items():
        check(sha(HERE / name) == checksum, "Training code changed")
    chosen = v24.js(OUT / "selected.json")
    winner = min(summary["trials"], key=lambda r:(-r["mean_macro_f1"], r["mean_val_loss"], r["backbone_lr"]))
    rate = winner["backbone_lr"]
    expected = p.recipe(reference, rate, audit["counts"], PLAN)
    expected["learning_rate_selection"] = dict(PLAN, pilot_run=RUN, selected_backbone_lr=rate)
    check(chosen == expected and winner == summary["winner"] and rate in PLAN["rates"], "Selection mismatch")
    return chosen, audit


def dry_check():
    """Check the full 30-epoch schedule, negative load tests and stopping rule without a training update."""
    torch.set_num_threads(2)
    reference, _ = p.inputs()
    cfg, audit = checked_recipe(reference)
    model = p.PartialClassifier()
    rate = cfg["optimizer"]["backbone_lr"]
    opt, sched = p.components(model, cfg, rate)
    orig = p.hashes(model)
    check(p.aggregate(orig) == audit["frozen_sha256"] and
          p.aggregate(orig, True) == audit["initial_trainable_sha256"], "Initial parameters changed")
    for idx, group in enumerate(opt.param_groups):
        initial = rate if group["role"] == "backbone" else .001
        factors = [sched.lr_lambdas[idx](i) for i in range(30)]
        check(group["lr"] == initial and factors[0] == 1 and factors[-1] == .01 and
              all(a > b for a,b in zip(factors, factors[1:])), "Invalid cosine schedule")
        for i, row in enumerate(v24.js(p.REF / "epochs.json")):
            check(math.isclose(.001*factors[i], row["lr"], rel_tol=1e-12), "24.a schedule mismatch")
    delta = p.delta(model)
    for case in ("extra", "missing", "shape"):
        bad = dict(delta)
        if case == "extra":
            bad["encoder.embeddings.cls_token"] = model.encoder.embeddings.cls_token.detach()
        elif case == "missing":
            del bad["head.bias"]
        else:
            bad["head.weight"] = bad["head.weight"][:1]
        try:
            p.restore(model, bad)
        except RuntimeError:
            continue
        raise RuntimeError("Accepted malformed checkpoint: " + case)
    check(p.hashes(model) == orig, "Invalid checkpoint changed weights")
    selection = p.settings.Selection(cfg)
    for i in range(1, 11):
        save, stop = selection.update(i, min(i,3)/10, 1.)
        check(save == (i <= 3) and stop == (i == 10), "Wrong early stopping")
    print("RECIPE PASS", "backbone", rate, "head", cfg["optimizer"]["head_lr"],
          "training_updates", 0, "test_images", 0, flush=True)


def train(run):
    check(re.fullmatch(r"experiment26-s42-[0-9]{8}T[0-9]{6}Z", run) is not None, "Fresh run ID required")
    target = safe(ROOT / "Results" / run)
    weights = safe(ROOT / "Checkpoints" / run)
    check(not target.exists() and not weights.exists() and shutil.disk_usage(ROOT).free > 3*2**30, "Output location")

    def execute(reference, records, guard):
        config, audit = checked_recipe(reference)
        hist, result = fit(config, records, guard, audit, target, checkpoints=weights)
        files = {n:sha(weights/n) for n in ("best.pt", "last.pt", "best_delta.safetensors")}
        check(result["delta_sha256"] == files["best_delta.safetensors"] and result["best_replayed"], "Delta replay")
        t.emit(target / "run.json", dict(run=run, pilot=RUN, files=files, status="PASS",
               completed=t.now(), initial_gpu=guard.start, monitor_samples=guard.samples,
               stop="early" if hist[-1]["stop"] else "maximum epochs", test_images_used=0,
               source={k:sha(HERE / k) for k in ("train26.py","fit26.py","bench26.py","partial26.py","screen26.json")}))
        print("TRAINING PASS", run, "best", result["best_epoch"], flush=True)
    guarded(execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Explicit new Experiment 26 run ID. Omit to validate on CPU only.")
    args = parser.parse_args()
    if args.run is None:
        dry_check()
    else:
        train(args.run)
