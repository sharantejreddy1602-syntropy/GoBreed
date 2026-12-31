"""GoBreed Experiment 26 pilot only. No test loader or full training launch."""
from pathlib import Path
import sys
import statistics as stats
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partial26 as p
from partial26 import HERE, torch, t, v24, check, now, sha, safe
from bench26 import guarded, PLAN, RUN, OUT
from fit26 import fit

FILES = ("screen26.json", "partial26.py", "bench26.py", "fit26.py", "pilot26.py")


def summarize(rate, history):
    window = [history[i-1]["val"] for i in PLAN["mean_val_macro_f1_epochs"]]
    best = max(history, key=lambda r: (r["val"]["macro_f1"], -r["val"]["loss"], -r["epoch"]))
    return dict(backbone_lr=rate, mean_macro_f1=stats.mean(r["macro_f1"] for r in window),
                mean_val_loss=stats.mean(r["loss"] for r in window),
                mean_accuracy=stats.mean(r["accuracy"] for r in window),
                best_epoch=best["epoch"], best_macro_f1=best["val"]["macro_f1"],
                best_accuracy=best["val"]["accuracy"], best_correct=best["val"]["correct"],
                mean_train_seconds=stats.mean(r["train"]["seconds"] for r in history),
                mean_val_seconds=stats.mean(r["val"]["seconds"] for r in history),
                peak_allocated_MiB=max(r["peak_mib"] for r in history))


def main(cfg, records, guard):
    started = time.perf_counter()
    check(not (OUT / "finished.json").exists(), "Pilot already complete")
    audit = v24.js(OUT / "updates.json")
    benchmark = v24.js(OUT / "benchmark.json")
    check(audit["status"] == benchmark["status"] == "PASS" and benchmark["initial_logits_bit_exact"]
          and audit["audit_sha256"] == sha(OUT / "weights.csv"), "Preflight required")
    check(PLAN == v24.js(OUT / "protocol.json") and PLAN["reference"] == p.REFERENCE
          and PLAN["epochs_per_rate"] == 10 and PLAN["mean_val_macro_f1_epochs"] == [8,9,10], "Protocol")
    code = {f:sha(HERE / f) for f in FILES}
    check(all(code[f] == h for f,h in benchmark["code"].items()), "Preflight code changed")
    start = dict(run=RUN, started=now(), code=code, gpu=guard.start, protocol=PLAN,
                 dependencies={str(k.relative_to(p.ROOT)):v for k,v in (p.PINNED | v24.CODE).items()},
                 audit_sha256=sha(OUT/"updates.json"), benchmark_sha256=sha(OUT/"benchmark.json"),
                 test_images_used=0)
    t.emit(OUT / "start.json", start)
    trials, rows = [], []
    for rate in PLAN["rates"]:
        settings = p.recipe(cfg, rate, audit["counts"], PLAN)
        directory = OUT / f"lr-{rate:g}"
        history, verified = fit(settings, records, guard, audit, directory)
        check(verified["updates"] == 920 and verified["best_replayed"], "Trial incomplete")
        summary = summarize(rate, history)
        check(summary["best_epoch"] == verified["best_epoch"], "Best epoch inconsistency")
        trials.append(summary)
        for r in history:
            rows.append(dict(initial_backbone_lr=rate, epoch=r["epoch"], head_lr=r["lr"],
                             backbone_lr=r["backbone_lr"], train_seconds=r["train"]["seconds"],
                             val_seconds=r["val"]["seconds"], train_images_per_second=r["train"]["images_per_s"],
                             train_loss=r["train"]["weighted_loss"], val_loss=r["val"]["loss"],
                             val_macro_f1=r["val"]["macro_f1"], val_accuracy=r["val"]["accuracy"],
                             correct=r["val"]["correct"], abstentions=r["val"]["abstained"],
                             peak_MiB=r["peak_mib"], reserved_MiB=r["reserved_mib"]))
        t.csv_out(OUT / "history.csv", rows)
        t.csv_out(OUT / "comparison.csv", trials)
        print(now(), f"mean F1 for epochs 8-10 at {rate:g} = {summary['mean_macro_f1']:.6f}", flush=True)
    winner = min(trials, key=lambda r: (-r["mean_macro_f1"], r["mean_val_loss"], r["backbone_lr"]))
    chosen = p.recipe(cfg, winner["backbone_lr"], audit["counts"], PLAN)
    chosen["learning_rate_selection"] = dict(PLAN, pilot_run=RUN, selected_backbone_lr=winner["backbone_lr"])
    t.emit(OUT / "selected.json", chosen)
    check(code == {f:sha(HERE/f) for f in FILES}, "Source changed during pilot")
    guard.check(poll=True)
    final = dict(status="PASS", run=RUN, finished=now(), trials=trials, winner=winner, epochs=len(rows),
                 steps=len(rows)*92, monitor_samples=guard.samples, train_screen_seconds=time.perf_counter()-started,
                 settings_sha256=sha(OUT / "selected.json"), official_training_started=False, test_images_used=0,
                 baseline_first_ten=summarize(0, v24.js(p.REF / "epochs.json")[:10]))
    t.emit(OUT / "finished.json", final)
    print(now(), "PILOT PASS", winner, flush=True)


if __name__ == "__main__":
    guarded(main)
