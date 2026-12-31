"""Recompute the GoBreed 26 pilot results offline from the exported files. Standard library only."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = "experiment26-pilot-s42-20261230T185850Z"
OUT = ROOT / "Results" / RUN
REF = ROOT / "Results/experiment24a-s42-20261230T072518Z"
CLASSES = ["Bargur", "Gir", "Hallikar", "Ongole", "Tharparkar"]
RATES = [3e-6, 1e-5, 3e-5]


def sha(path):
    assert path.resolve() == path and path.is_relative_to(ROOT)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def close(a, b, epsilon=1e-11):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=epsilon), (a, b)


def preflight():
    plan = read(OUT / "protocol.json")
    assert plan == read(HERE / "screen26.json") and plan["rates"] == RATES and plan["seed"] == 42
    assert plan["mean_val_macro_f1_epochs"] == [8,9,10] and plan["epochs_per_rate"] == 10
    start = read(OUT / "start.json")
    for root, digests in [(ROOT, start["dependencies"]), (HERE, start["code"])]:
        for n, h in digests.items():
            assert sha(root / n) == h, n
    a, b = read(OUT / "updates.json"), read(OUT / "benchmark.json")
    assert start["protocol"] == plan and start["test_images_used"] == a["test_images_used"] == b["test_images_used"] == 0
    assert sha(OUT / "updates.json") == start["audit_sha256"] and sha(OUT / "benchmark.json") == start["benchmark_sha256"]
    assert a["status"] == b["status"] == "PASS" and a["exact_restore"] and b["initial_logits_bit_exact"]
    assert sha(OUT / "weights.csv") == a["audit_sha256"]
    tensors = rows(OUT / "weights.csv")
    assert len({r["name"] for r in tensors}) == len(tensors) == 442
    allowed = ["encoder.encoder.layer.22","encoder.encoder.layer.23","encoder.layernorm","head"]
    assert a["allowlist"] == allowed
    counts = Counter()
    nparams = Counter()
    for r in tensors:
        k = next((x for x in allowed if r["name"].startswith(x+".")), "frozen")
        active = k != "frozen"
        assert active == (r["before"] != r["after"]) == (r["trainable"] == "True") == (r["updated"] == "True")
        assert active == bool(r["gradient_l2"]) == (r["dtype"] == "torch.float32")
        if active:
            assert 0 < float(r["gradient_l2"]) < math.inf
        counts[k] += 1
        nparams[k] += int(r["size"])
    assert [counts[k] for k in allowed] == [18,18,2,2] and counts["frozen"] == 402
    assert [nparams[k] for k in allowed] == [12598272,12598272,2048,5125] and nparams["frozen"] == 279174144
    for k, n in nparams.items():
        assert a["counts"][k] == n
    assert a["counts"]["trainable"] == 25203717
    assert len(set(b["train_indices"])) == 32 and b["settings"] == plan["benchmark"]
    for mode in ("frozen", "partial"):
        perf = b[mode]
        times = perf["step_seconds"]
        assert len(times) == 30 and min(times) > 0 and perf["batch_size"] == 32
        close(32*len(times)/sum(times), perf["images_per_second"])
        close(st.mean(times)*1000, perf["mean_ms"])
        close(st.median(times)*1000, perf["median_ms"])
        assert 0 < perf["peak_allocated_MiB"] <= perf["peak_reserved_MiB"] < 0.25*b["gpu"]["total_MiB"]
    return a


def validate_csv(path, reference, scores):
    names = CLASSES + ["abstain"]
    cm = [[0]*6 for _ in CLASSES]
    predictions = rows(path)
    losses = []
    assert len(predictions) == len(reference) == len({r["sha256"] for r in predictions}) == 605
    for r, expected in zip(predictions, reference, strict=True):
        for k in ("relative_path","animal_id","split_group","keep_together","breed","sha256","method"):
            assert r[k] == expected[k], k
        assert r["relative_path"].startswith("val/")
        i, j = CLASSES.index(r["breed"]), names.index(r["prediction"])
        cm[i][j] += 1
        assert int(r["correct"]) == int(i == j)
        if r["method"] == "miss":
            assert j == 5 and not any(r["prob_"+b] for b in CLASSES)
        else:
            probs = [float(r["prob_"+b]) for b in CLASSES]
            close(sum(probs), 1, 3e-7)
            assert j == probs.index(max(probs)) and all(0 <= v <= 1 for v in probs)
            losses.append(-math.log(probs[i]))
    assert cm == scores["confusion_matrix"] and sum(row[-1] for row in cm) == 6 and len(losses) == 599
    close(st.mean(losses), scores["loss"], 3e-6)
    f1 = []
    for i, breed in enumerate(CLASSES):
        correct = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        value = 2*correct/(support+predicted)
        info = scores["breeds"][breed]
        assert support == info["support"]
        close(correct/predicted if predicted else 0, info["precision"])
        close(correct/support, info["recall"])
        close(value, info["f1"])
        f1.append(value)
    hits = sum(row[i] for i, row in enumerate(cm))
    assert hits == scores["correct"]
    close(hits/605, scores["accuracy"])
    close(st.mean(f1), scores["macro_f1"])
    return st.mean(f1)


def trial(rate):
    a = read(OUT / "updates.json")
    directory = OUT / f"lr-{rate:g}"
    settings = read(directory / "settings.json")
    cfg = read(REF / "settings.json")
    for k in ("loader","loss","weighting","augmentation","mask_run","early_stopping","seed"):
        assert cfg[k] == settings[k]
    assert all(settings["data"][k] == v for k,v in cfg["data"].items() if k != "alternate_evaluation")
    assert settings["optimizer"]["backbone_lr"] == rate and settings["optimizer"]["head_lr"] == .001
    check = read(directory/"verified.json")
    assert check["status"] == "PASS" and check["test_images_used"] == 0 and check["best_replayed"]
    assert check["updates"] == 920 and check["epochs"] == check["reference_epochs_checked"] == 10
    assert a["frozen_sha256"] == check["frozen_sha256"] == check["final_frozen_sha256"]
    assert a["initial_trainable_sha256"] == check["initial_trainable_sha256"] != check["final_trainable_sha256"]
    assert a["initial_head_sha256"] == check["initial_head_sha256"] and check["changed_tensors"] == 40
    ref = rows(REF / "validation_predictions.csv")
    history = read(directory/"epochs.json")
    base = read(REF/"epochs.json")[:10]
    assert len(history) == 10
    scores = []
    for i,(r,b) in enumerate(zip(history, base, strict=True), 1):
        assert r["epoch"] == b["epoch"] == i and r["updates"] == 92*i
        factor = .01 + .99*(1+math.cos(math.pi*(i-1)/29))/2
        close(r["lr"], .001*factor)
        close(r["backbone_lr"], rate*factor)
        for part in ("train","val"):
            keys = ["order_sha256","view_sha256","masked","original","abstained","images","classified","batches"]
            if part == "train":
                keys += ["draw_sha256","operations","augmented"]
            assert all(r[part][k] == b[part][k] for k in keys)
        assert r["train"]["classified"] == 2919 and r["val"]["classified"] == 599
        scores.append(validate_csv(directory/f"epoch-{i:02}"/"validation_predictions.csv", ref, r["val"]))
    best = max(history, key=lambda r:(r["val"]["macro_f1"], -r["val"]["loss"], -r["epoch"]))
    assert check["best_epoch"] == best["epoch"] and check["best_validation"] == best["val"]
    assert sha(directory/"validation_predictions.csv") == sha(directory/f"epoch-{best['epoch']:02}"/"validation_predictions.csv")
    return dict(rate=rate, mean_f1=st.mean(scores[-3:]), mean_loss=st.mean(x["val"]["loss"] for x in history[-3:]),
                mean_accuracy=st.mean(x["val"]["accuracy"] for x in history[-3:]), best_epoch=best["epoch"],
                best_f1=max(scores), best_accuracy=best["val"]["accuracy"], best_correct=best["val"]["correct"])


def audit():
    a = preflight()
    data = [trial(rate) for rate in RATES]
    final = read(OUT / "finished.json")
    selected = read(OUT / "selected.json")
    assert final["status"] == "PASS" and final["steps"] == 2760 and final["epochs"] == 30
    assert final["test_images_used"] == 0 and not final["official_training_started"]
    assert sha(OUT/"selected.json") == final["settings_sha256"]
    for r, summary in zip(data, final["trials"], strict=True):
        for key,field in [("rate","backbone_lr"),("mean_f1","mean_macro_f1"),("mean_loss","mean_val_loss"),
                          ("mean_accuracy","mean_accuracy"),("best_epoch","best_epoch"),("best_f1","best_macro_f1"),
                          ("best_accuracy","best_accuracy"),("best_correct","best_correct")]:
            close(r[key], summary[field])
    winner = min(data, key=lambda r:(-r["mean_f1"],r["mean_loss"],r["rate"]))
    assert winner["rate"] == final["winner"]["backbone_lr"] == selected["optimizer"]["backbone_lr"]
    assert selected["optimizer"]["head_lr"] == .001 and not selected["data"]["test_access"]
    assert selected["model"]["trainable_modules"] == a["allowlist"] and not selected["model"]["use_trained_state"]
    check = read(OUT/f"lr-{winner['rate']:g}"/"settings.json")
    assert {k:v for k,v in selected.items() if k != "learning_rate_selection"} == {
        k:v for k,v in check.items() if k != "learning_rate_selection"}
    assert len(rows(OUT/"history.csv")) == 30 and len(rows(OUT/"comparison.csv")) == 3
    return dict(status="PASS", run=RUN, selected_backbone_lr=winner["rate"], head_lr=.001,
                trials=data, train_steps=2760, validation_rows_recomputed=18150, distinct_validation_images=605,
                test_images_used=0, trainable_parameters=25203717, frozen_parameters=279174144,
                benchmark_timing_checked=True, weight_audit_checked=True, frozen_hashes_identical=True,
                matching_input_audits=30, best_epochs_replayed=3, settings_sha256=sha(OUT/"selected.json"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    print(json.dumps(audit(), indent=2))
