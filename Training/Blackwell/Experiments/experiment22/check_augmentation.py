"""Check Experiment 22 parameter draws using metadata only. Print JSON to stdout."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "Training/working/processed.csv").is_file())
sys.path.insert(0, str(HERE))
from augmentation_parameters import draw, fit_frame, KEYS


def check():
    policy_file = HERE / "experiment22.json"
    cfg = json.loads(policy_file.read_bytes())
    prior = HERE.parent / "dinov2_reg_large_4164" / "experiment21.json"
    assert sha256(prior.read_bytes()).hexdigest() == cfg["baseline"]["settings_sha256"]
    original = json.loads(prior.read_bytes())
    for key in original:
        if key not in ("name", "data", "experiment"):
            assert original[key] == cfg[key], key
    assert cfg["experiment"] == 22 and cfg["seed"] == 42
    assert cfg["data"] == {**original["data"], "augmentation": True}
    assert not cfg["data"]["test_access"] and cfg["augmentation"]["scope"] == "train"
    assert draw(cfg, {"split":"val"}, 1) is draw(cfg, {"split":"test"}, 1) is None
    audit = ROOT / "Training" / "working" / "processed.csv"
    assert sha256(audit.read_bytes()).hexdigest() == cfg["baseline"]["processed_index_sha256"]
    with audit.open(encoding="utf-8-sig", newline="") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert len(train) == len({r["source_sha256"] for r in train}) == 2928
    sizes = Counter((int(r["resized_width"]), int(r["resized_height"])) for r in train)
    ops = cfg["augmentation"]["transforms"]
    assert tuple(ops) == KEYS and all(0 < op["p"] < 1 for op in ops.values())
    p_none = math.prod(1.0 - op["p"] for op in ops.values())
    worst_scale = 1.0
    # Both bounding extents grow monotonically through five degrees for these shapes.
    for w,h in sizes:
        assert max(w,h) == 224 and min(w,h) / max(w,h) > math.tan(math.radians(5))
        for angle in (-5.0, 0, 5.0):
            for dx in (-5, 0, 5):
                for dy in (-5, 0, 5):
                    for z in (0.94, 0.98, 1):
                        scale, margin = fit_frame(w,h,angle,z,dx,dy)
                        assert margin >= -1e-9 and 0 < scale <= 1
                        worst_scale = min(worst_scale, scale)
    tally, multi = Counter(), Counter()
    epochs = cfg["schedule"]["max_epochs"]
    for e in range(1, epochs+1):
        for row in train:
            v = draw(cfg, row, e)
            tally.update(v["active"])
            multi[len(v["active"])] += 1
            assert -5 <= v["degrees"] <= 5
            assert 0.95 <= v["brightness"] <= 1.05 and 0.95 <= v["contrast"] <= 1.05
            assert -5 <= v["dx"] <= 5 and -5 <= v["dy"] <= 5
            assert ("translation" in v["active"]) == bool(v["dx"] or v["dy"])
            assert v["zoom_factor"] == 1 or 0.94 <= v["zoom_factor"] <= 0.98
            assert v["edge_margin_px"] >= -1e-9 and worst_scale-1e-9 <= v["scale"] <= 1
            if not v["active"]:
                assert v["brightness"] == v["contrast"] == v["scale"] == 1
                assert v["degrees"] == 0 and not v["flip"]
            if e == 1:
                assert v == draw(cfg, row, e)
    visits = len(train) * epochs
    assert sum(multi.values()) == visits
    freq = {k:round(tally[k]/visits, 6) for k in KEYS}
    assert all(abs(freq[k] - ops[k]["p"]) < 0.01 for k in KEYS)
    return dict(status="PASS", scope="Parameter and rectangle simulation only", training_photos=len(train),
                hypothetical_epochs=epochs, draws=visits, shape_count=len(sizes), photos_224x168=sizes[(224,168)],
                expected_no_op=round(p_none, 8), expected_any=round(1-p_none, 8), observed_selection_rates=freq,
                counts_by_number_selected=dict(sorted(multi.items())), out_of_frame_rectangles=0,
                worst_case_scale_relative_to_base=round(worst_scale,6),
                repeated_first_epoch_matches=True, no_draw_for_validation_or_test=True,
                baseline_settings_match=True, optimizer_updates=0,
                policy_sha256=sha256(policy_file.read_bytes()).hexdigest(),
                sampler_sha256=sha256((HERE/"augmentation_parameters.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the checks are enabled.")
    print(json.dumps(check(), indent=2))
