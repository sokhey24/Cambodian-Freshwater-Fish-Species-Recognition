"""Leakage-free stratified dataset split (70/15/15) keeping duplicate groups together.

Reads dataset/metadata/manifest.json (from validate_and_dedup.py) and writes
dataset/splits/split_manifest.json.

Duplicate groups stay in the same split. The test set is frozen by marking every
entry with its assigned split.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    METADATA_DIR,
    SPLITS_DIR,
    GLOBAL_SEED,
    load_class_map,
)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SPLIT_NAMES = ("train", "val", "test")


def load_approved_classes() -> tuple[list[str], dict[str, int]]:
    _, classes = load_class_map()
    class_names = [c["class_name"] for c in classes]
    return class_names, {c["class_name"]: c["class_id"] for c in classes}


def group_entries(entries: list[dict], class_id_map: dict[str, int]) -> list[list[int]]:
    ids = [entry.get("id") for entry in entries]
    if any(not isinstance(entry_id, str) or not entry_id for entry_id in ids):
        raise ValueError("Every manifest entry must have a non-empty string id.")
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest entry IDs must be unique.")

    for entry in entries:
        class_name = entry.get("class_name")
        if class_name not in class_id_map or entry.get("class_id") != class_id_map[class_name]:
            raise ValueError(
                f"Entry {entry['id']} is not one of the approved class-map entries."
            )

    parent = list(range(len(entries)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    index_of_entry = {entry_id: index for index, entry_id in enumerate(ids)}
    for i, entry in enumerate(entries):
        dup = entry.get("duplicate_of")
        if dup is not None:
            if dup not in index_of_entry:
                raise ValueError(f"Entry {entry['id']} refers to unknown duplicate id {dup!r}.")
            union(i, index_of_entry[dup])

    groups = defaultdict(list)
    for i in range(len(entries)):
        groups[find(i)].append(i)

    result = []
    for members in groups.values():
        group_classes = {entries[index]["class_name"] for index in members}
        if len(group_classes) != 1:
            raise ValueError(
                "A duplicate group contains multiple classes; review its labels before splitting: "
                + ", ".join(entries[index]["id"] for index in members)
            )
        result.append(members)
    return result


def assign_class_groups(
    groups: list[list[int]], seed: int
) -> dict[int, str]:
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    targets = {
        "train": sum(map(len, groups)) * TRAIN_RATIO,
        "val": sum(map(len, groups)) * VAL_RATIO,
        "test": sum(map(len, groups)) * TEST_RATIO,
    }
    counts = {split: 0 for split in SPLIT_NAMES}
    assigned: dict[int, str] = {}

    for position, members in enumerate(groups):
        remaining_groups = len(groups) - position
        empty_splits = [split for split in SPLIT_NAMES if counts[split] == 0]
        candidates = empty_splits if remaining_groups == len(empty_splits) else list(SPLIT_NAMES)
        split = min(
            candidates,
            key=lambda candidate: (
                counts[candidate] / max(targets[candidate], 1),
                SPLIT_NAMES.index(candidate),
            ),
        )
        for index in members:
            assigned[index] = split
        counts[split] += len(members)
    return assigned


def main() -> int:
    manifest_path = METADATA_DIR / "manifest.json"
    if not manifest_path.exists():
        print(f"[ERROR] manifest.json not found at {manifest_path}. Run validate_and_dedup.py first.")
        return 1

    with manifest_path.open(encoding="utf-8") as f:
        manifest = json.load(f)

    try:
        class_names, class_id_map = load_approved_classes()
        entries = manifest.get("entries")
        if not isinstance(entries, list):
            raise ValueError("manifest.json must contain an entries list.")
        if manifest.get("classes") != class_names:
            raise ValueError("manifest classes do not match the approved class map.")
        groups = group_entries(entries, class_id_map)
    except (KeyError, TypeError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    class_groups = defaultdict(list)
    for group in groups:
        class_groups[entries[group[0]]["class_name"]].append(group)

    assignments = {}
    for class_name in class_names:
        assignments.update(
            assign_class_groups(
                class_groups.get(class_name, []),
                GLOBAL_SEED,
            )
        )

    # Build output.
    for i, entry in enumerate(entries):
        entry["split"] = assignments[i]

    per_class_counts = {
        class_name: {
            split: sum(
                1
                for entry in entries
                if entry["class_name"] == class_name and entry["split"] == split
            )
            for split in SPLIT_NAMES
        }
        for class_name in class_names
    }
    split_manifest = {
        "generated_by": "training/split_dataset.py",
        "seed": GLOBAL_SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "num_classes": len(class_names),
        "classes": class_names,
        "total_entries": len(entries),
        "counts": {
            split: sum(1 for entry in entries if entry["split"] == split)
            for split in SPLIT_NAMES
        },
        "per_class_counts": per_class_counts,
        "entries": entries,
    }

    out_path = SPLITS_DIR / "split_manifest.json"
    out_path.write_text(json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[DONE] seed={GLOBAL_SEED} total={len(entries)}")
    print(f"[DONE] train={split_manifest['counts']['train']} "
          f"val={split_manifest['counts']['val']} "
          f"test={split_manifest['counts']['test']}")
    print(f"[DONE] split_manifest: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
