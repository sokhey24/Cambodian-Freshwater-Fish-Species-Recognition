"""Validate raw images and detect duplicates/exact duplicates.

Reads dataset/raw/<class_name>/ and dataset/metadata/class_map.json.
Writes dataset/metadata/manifest.json and dataset/metadata/duplicate_report.json.

SHA-256 detects exact duplicates; pHash (via imagehash) detects near-duplicates.
"""

import json
import hashlib
import sys
from itertools import combinations
from pathlib import Path
from collections import defaultdict

from PIL import Image
import imagehash

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    METADATA_DIR,
    RAW_DIR,
    PROJECT_ROOT,
    load_class_map,
    ensure_dirs,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
PHASH_DISTANCE_THRESHOLD = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(path: Path) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        return str(imagehash.phash(img))


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def main() -> int:
    ensure_dirs()
    _, classes = load_class_map()
    class_names = [c["class_name"] for c in classes]

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw dir:      {RAW_DIR}")
    print(f"Classes:      {class_names}")

    manifest_entries = []
    expected_names = set(class_names)
    unexpected_dirs = sorted(
        p.name for p in RAW_DIR.iterdir() if p.is_dir() and p.name not in expected_names
    )
    if unexpected_dirs:
        raise ValueError(
            "Raw dataset contains unapproved class directories: "
            + ", ".join(unexpected_dirs)
        )

    for class_name in class_names:
        class_dir = RAW_DIR / class_name
        if not class_dir.exists():
            print(f"[WARN] Missing class directory: {class_dir}")
            continue
        files = sorted(p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        print(f"[INFO] {class_name}: {len(files)} image(s)")

        for idx, path in enumerate(files, start=1):
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    width, height = img.size
            except Exception as exc:
                print(f"[ERROR] Cannot open {path}: {exc}")
                continue

            entry = {
                "id": f"{class_name}_{idx:05d}",
                "class_name": class_name,
                "class_id": next(c["class_id"] for c in classes if c["class_name"] == class_name),
                "path": str(path.relative_to(PROJECT_ROOT)),
                "width": width,
                "height": height,
                "mode": "RGB",
                "sha256": sha256_file(path),
            }
            try:
                entry["phash"] = compute_phash(path)
            except Exception as exc:
                entry["phash"] = None
                print(f"[WARN] pHash failed for {path}: {exc}")
            entry["duplicate_of"] = None
            entry["duplicate_reason"] = None
            manifest_entries.append(entry)

    # Build connected duplicate groups so overlapping exact/near matches stay together.
    parent = list(range(len(manifest_entries)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    exact_groups = {}
    for index, entry in enumerate(manifest_entries):
        exact_groups.setdefault(entry["sha256"], []).append(index)
    for indices in exact_groups.values():
        for index in indices[1:]:
            union(indices[0], index)

    phash_buckets = defaultdict(list)
    for index, entry in enumerate(manifest_entries):
        if entry["phash"] is None:
            continue
        value = int(entry["phash"], 16)
        for bucket_index in range(5):
            phash_buckets[(bucket_index, (value >> (bucket_index * 13)) & 0x1FFF)].append(
                index
            )

    candidate_pairs = set()
    for indices in phash_buckets.values():
        candidate_pairs.update(combinations(indices, 2))
    for left, right in candidate_pairs:
        if hamming_distance(
            manifest_entries[left]["phash"], manifest_entries[right]["phash"]
        ) <= PHASH_DISTANCE_THRESHOLD:
            union(left, right)

    grouped_indices = {}
    for index in range(len(manifest_entries)):
        grouped_indices.setdefault(find(index), []).append(index)

    duplicate_groups = []
    for indices in grouped_indices.values():
        if len(indices) < 2:
            continue
        primary = indices[0]
        group_ids = [manifest_entries[index]["id"] for index in indices]
        for index in indices[1:]:
            manifest_entries[index]["duplicate_of"] = manifest_entries[primary]["id"]
            manifest_entries[index]["duplicate_reason"] = (
                "sha256_exact"
                if manifest_entries[index]["sha256"] == manifest_entries[primary]["sha256"]
                else "phash_near"
            )
        exact = all(
            manifest_entries[index]["sha256"] == manifest_entries[primary]["sha256"]
            for index in indices
        )
        duplicate_groups.append(
            {
                "kind": "sha256" if exact else "phash",
                "ids": group_ids,
            }
        )

    total = len(manifest_entries)
    duplicate_count = sum(1 for e in manifest_entries if e["duplicate_reason"] is not None)
    unique_count = total - duplicate_count

    manifest = {
        "generated_by": "training/validate_and_dedup.py",
        "source_raw_dir": str(RAW_DIR),
        "class_map": str(METADATA_DIR / "class_map.json"),
        "total_images": total,
        "unique_images": unique_count,
        "duplicate_images": duplicate_count,
        "classes": class_names,
        "entries": manifest_entries,
    }

    duplicate_report = {
        "generated_by": "training/validate_and_dedup.py",
        "total_images": total,
        "unique_images": unique_count,
        "duplicate_images": duplicate_count,
        "exact_duplicates": sum(1 for d in duplicate_groups if d["kind"] == "sha256"),
        "near_duplicates": sum(1 for d in duplicate_groups if d["kind"] == "phash"),
        "phash_distance_threshold": PHASH_DISTANCE_THRESHOLD,
        "duplicate_groups": duplicate_groups,
        "recommendation": (
            "Remove or manually verify duplicate images before splitting "
            "(training/split_dataset.py keeps duplicate groups together)."
        ),
    }

    manifest_path = METADATA_DIR / "manifest.json"
    report_path = METADATA_DIR / "duplicate_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(duplicate_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE] total={total} unique={unique_count} duplicates={duplicate_count}")
    print(f"[DONE] manifest: {manifest_path}")
    print(f"[DONE] report:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
