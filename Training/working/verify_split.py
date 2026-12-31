"""Check the working manifest and photo bytes without evaluating any model."""
import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import random
def pick_for_validation(group_rows, old_split, count):
    # Keep every pre-linked family in place. No single added group may
    # account for a majority of the 39 Ongole validation photos.
    pool = [g for g in group_rows if g["breed"] == "Ongole"
            and g["split"] == old_split and not g["keep_together"]
            and int(g["photo_count"]) * 2 < 39]
    pool.sort(key=lambda g: int(g["split_group"].split()[-1]))
    random.Random(42).shuffle(pool)
    # Move whole groups, retaining as many animal IDs as possible in the
    # original split. Then keep as many distinct groups as possible there.
    best = {0: (0, 0, ())}
    for g in pool:
        for n, (animals, folders, selection) in list(best.items()):
            nxt = n + int(g["photo_count"])
            candidate = (animals + int(g["animal_count"]), folders + 1,
                         selection + (g["split_group"],))
            if nxt <= count and (nxt not in best or candidate[:2] < best[nxt][:2]):
                best[nxt] = candidate
    return set(best[count][2])

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "Working Split"
E = ROOT / "Dataset Split"
SPLITS = ("train", "val", "test")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_csv(path, expected=None):
    raw = path.read_bytes()
    if expected:
        require(hashlib.sha256(raw).hexdigest() == expected, str(path))
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def check_bytes(r):
    data = (W / r["relative_path"]).read_bytes()
    require(hashlib.sha256(data).hexdigest() == r["sha256"], r["relative_path"])
    return len(data)


def verify():
    historical = read_csv(E / "manifest.csv", "072797d652573ac5f0bbc37e920285eac7b9508f320102cc27e961f2c9469d6f")
    working = read_csv(W / "manifest.csv", "42bfb3ae501a3005ccf3e7eed219ef57ccb037008f7b40b01490ac6f3f42d4f4")
    groups = [g for g in read_csv(E / "groups.csv") if g["split_group"] != "Ongole 2"]
    moved = pick_for_validation(groups, "train", 29) | pick_for_validation(groups, "test", 3)
    baseline = {r["sha256"]: r for r in historical if r["animal_id"] != "Ongole 2"}
    excluded = {r["sha256"] for r in historical if r["animal_id"] == "Ongole 2"}
    require(len(excluded) == 61 and excluded == {r["sha256"] for r in read_csv(W / "excluded.csv")}, "Exclusions")
    require(len(working) == len(baseline) == 4164, "Photo count")
    require({r["sha256"] for r in working} == set(baseline) ==
            {r["sha256"] for r in read_csv(W / "GoBreed_classification_images.csv")}, "Membership")
    for row in working:
        original = baseline[row["sha256"]].copy()
        if original["split_group"] in moved:
            original["split"] = "val"
            original["relative_path"] = "val/" + original["relative_path"].split("/", 1)[1]
        require(row == original, row["relative_path"])
    for key in ("sha256", "pixel_sha256", "canonical_sha256", "animal_id", "split_group", "keep_together"):
        parts = defaultdict(set)
        for row in working:
            if row[key]:
                parts[row[key]].add(row["split"])
        require(all(len(v) == 1 for v in parts.values()), "Overlap in " + key)
    counts = read_csv(W / "breed_counts.csv")
    for entry in counts:
        for split in (*SPLITS, "total"):
            sub = [r for r in working if entry["breed"] in ("Total", r["breed"])
                   and split in ("total", r["split"])]
            for col, val in (("photos", len(sub)), ("groups", len({r["split_group"] for r in sub})),
                             ("animal_ids", len({r["animal_id"] for r in sub}))):
                require(int(entry[split + "_" + col]) == val, entry["breed"] + " " + split)
    group_counts = Counter(r["relative_path"].rsplit("/", 1)[0] for r in working)
    require(group_counts == {g["relative_folder"]: int(g["photo_count"]) for g in read_csv(W / "groups.csv")}, "Folders")
    require(Counter(r["split"] for r in working if r["breed"] == "Ongole") ==
            {"train": 183, "val": 39, "test": 39}, "Ongole counts")
    actual = {p.relative_to(W).as_posix() for s in SPLITS for p in (W / s).rglob("*") if p.is_file()}
    require(actual == {r["relative_path"] for r in working}, "File inventory")
    with ThreadPoolExecutor(max_workers=6) as pool:
        nbytes = sum(pool.map(check_bytes, working))
    print(f"Verified {len(working):,} photos ({nbytes:,} bytes). No recorded group or image overlap.")
    print("Ongole training 183, validation 39, test 39. All other breeds unchanged.")


if __name__ == "__main__":
    verify()
