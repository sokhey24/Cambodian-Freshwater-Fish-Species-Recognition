"""Shared helpers for the training pipeline."""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
METADATA_DIR = DATASET_DIR / "metadata"
RAW_DIR = DATASET_DIR / "raw"
SPLITS_DIR = DATASET_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
GRAPHS_DIR = RESULTS_DIR / "graphs"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
GLOBAL_SEED = 42


def load_class_map() -> tuple[dict, list[dict]]:
    path = METADATA_DIR / "class_map.json"
    if not path.exists():
        raise FileNotFoundError(f"class_map.json not found at {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    classes = sorted(data["classes"], key=lambda c: c["class_id"])
    validate_class_map(data, classes)
    return data, classes


def validate_class_map(data: dict, classes: list[dict]) -> None:
    class_ids = [item["class_id"] for item in classes]
    class_names = [item["class_name"] for item in classes]
    if (
        data.get("num_classes") != 5
        or len(classes) != 5
        or class_ids != list(range(5))
        or any(not isinstance(name, str) or not name for name in class_names)
        or len(set(class_names)) != 5
    ):
        raise ValueError(
            "class_map.json must define exactly five uniquely named classes "
            "with class_id values 0 through 4."
        )


def load_split_manifest() -> tuple[dict, list[dict], str]:
    path = SPLITS_DIR / "split_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"split_manifest.json not found at {path}. Run training/split_dataset.py first."
        )

    with path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    _, classes = load_class_map()
    class_names = [item["class_name"] for item in classes]

    if (
        manifest.get("seed") != GLOBAL_SEED
        or manifest.get("ratios") != {"train": 0.7, "val": 0.15, "test": 0.15}
        or manifest.get("num_classes") != len(class_names)
        or manifest.get("classes") != class_names
    ):
        raise ValueError("split_manifest.json does not match the approved classes and split settings.")

    entries = manifest.get("entries")
    if not isinstance(entries, list) or manifest.get("total_entries") != len(entries):
        raise ValueError("split_manifest.json has an invalid entries list or total_entries count.")

    class_id_map = {item["class_name"]: item["class_id"] for item in classes}
    entry_by_id = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid split-manifest entry: {entry!r}")
        entry_id = entry.get("id")
        class_name = entry.get("class_name")
        if (
            not isinstance(entry_id, str)
            or not entry_id
            or entry_id in entry_by_id
            or not isinstance(class_name, str)
            or class_name not in class_id_map
            or entry.get("class_id") != class_id_map[class_name]
            or entry.get("split") not in {"train", "val", "test"}
            or not isinstance(entry.get("path"), str)
            or not entry["path"]
        ):
            raise ValueError(f"Invalid or unapproved split-manifest entry: {entry!r}")
        entry_by_id[entry_id] = entry

    for entry in entries:
        duplicate_id = entry.get("duplicate_of")
        if duplicate_id is None:
            continue
        if not isinstance(duplicate_id, str):
            raise ValueError(f"Entry {entry['id']} has an invalid duplicate id.")
        duplicate = entry_by_id.get(duplicate_id)
        if duplicate is None:
            raise ValueError(
                f"Entry {entry['id']} refers to unknown duplicate id {duplicate_id!r}."
            )
        if (
            duplicate["split"] != entry["split"]
            or duplicate["class_name"] != entry["class_name"]
        ):
            raise ValueError(f"Duplicate group for {entry['id']} leaks across classes or splits.")

    counts = {
        split: sum(entry["split"] == split for entry in entries)
        for split in ("train", "val", "test")
    }
    if manifest.get("counts") != counts:
        raise ValueError("split_manifest.json split counts do not match its entries.")

    return manifest, classes, hashlib.sha256(path.read_bytes()).hexdigest()


def class_names_from_map() -> list[str]:
    _, classes = load_class_map()
    return [c["class_name"] for c in classes]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dirs() -> None:
    for d in (METADATA_DIR, SPLITS_DIR, MODELS_DIR, METRICS_DIR, GRAPHS_DIR, CONFUSION_DIR, RAW_DIR):
        d.mkdir(parents=True, exist_ok=True)
