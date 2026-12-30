"""Focused tests for class enforcement, grouped splitting, and shared preprocessing."""

import json

import numpy as np
import pytest
from PIL import Image

from backend.app.utils.preprocessing import (
    preprocess_mobilenetv2_numpy,
    prepare_rgb_image,
)
from training.common import load_class_map, load_split_manifest, validate_class_map
from training.split_dataset import assign_class_groups, group_entries
from training import split_dataset, train_yolo, validate_and_dedup
from training.evaluate import compute_metrics, save_metric_artifacts
from training.train_yolo import ALLOWED_MODELS


def test_class_map_requires_exact_five_ordered_ids():
    classes = [{"class_id": index, "class_name": f"class_{index}"} for index in range(5)]
    class_map = {"num_classes": 5, "classes": classes}
    validate_class_map(class_map, classes)

    with pytest.raises(ValueError, match="exactly five"):
        validate_class_map({"num_classes": 4, "classes": classes[:4]}, classes[:4])


def test_duplicate_entry_references_are_grouped_by_id():
    entries = [
        {"id": "fish_a", "class_name": "approved", "class_id": 0, "duplicate_of": None},
        {"id": "fish_b", "class_name": "approved", "class_id": 0, "duplicate_of": "fish_a"},
    ]

    groups = group_entries(entries, {"approved": 0})

    assert groups == [[0, 1]]


def test_stratified_assignment_stays_close_to_70_15_15():
    groups = [[index] for index in range(20)]

    assignments = assign_class_groups(groups, seed=42)
    counts = {split: list(assignments.values()).count(split) for split in ("train", "val", "test")}

    assert counts == {"train": 14, "val": 3, "test": 3}


def test_duplicate_members_get_the_same_split():
    groups = [[0, 1], *[[index] for index in range(2, 20)]]

    assignments = assign_class_groups(groups, seed=42)

    assert assignments[0] == assignments[1]


def test_opencv_bgr_input_becomes_resized_rgb_and_imagenet_normalized():
    bgr_red = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr_red[:, :, 2] = 255

    rgb_image = prepare_rgb_image(bgr_red)
    normalized = preprocess_mobilenetv2_numpy(bgr_red)

    assert rgb_image.size == (224, 224)
    assert rgb_image.getpixel((0, 0)) == (255, 0, 0)
    assert normalized.shape == (224, 224, 3)
    assert normalized[0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229)


@pytest.mark.slow
def test_generated_duplicate_manifest_keeps_images_in_one_split(tmp_path, monkeypatch):
    class_map, classes = load_class_map()
    class_name = classes[0]["class_name"]
    raw_dir = tmp_path / "dataset" / "raw"
    class_dir = raw_dir / class_name
    metadata_dir = tmp_path / "dataset" / "metadata"
    splits_dir = tmp_path / "dataset" / "splits"
    class_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)

    image_path = class_dir / "fish-a.png"
    Image.new("RGB", (32, 24), color="blue").save(image_path)
    (class_dir / "fish-b.png").write_bytes(image_path.read_bytes())

    monkeypatch.setattr(validate_and_dedup, "load_class_map", lambda: (class_map, classes))
    monkeypatch.setattr(validate_and_dedup, "RAW_DIR", raw_dir)
    monkeypatch.setattr(validate_and_dedup, "METADATA_DIR", metadata_dir)
    monkeypatch.setattr(validate_and_dedup, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        validate_and_dedup,
        "ensure_dirs",
        lambda: (raw_dir.mkdir(parents=True, exist_ok=True), metadata_dir.mkdir(exist_ok=True)),
    )
    assert validate_and_dedup.main() == 0

    monkeypatch.setattr(split_dataset, "METADATA_DIR", metadata_dir)
    monkeypatch.setattr(split_dataset, "SPLITS_DIR", splits_dir)
    monkeypatch.setattr(
        split_dataset,
        "load_approved_classes",
        lambda: (
            [item["class_name"] for item in classes],
            {item["class_name"]: item["class_id"] for item in classes},
        ),
    )
    assert split_dataset.main() == 0

    manifest = json.loads((metadata_dir / "manifest.json").read_text(encoding="utf-8"))
    split = json.loads((splits_dir / "split_manifest.json").read_text(encoding="utf-8"))
    first, second = manifest["entries"]
    assert second["duplicate_of"] == first["id"]
    assert isinstance(second["duplicate_of"], str)
    assert split["entries"][0]["split"] == split["entries"][1]["split"]


def test_frozen_split_has_the_approved_classes_and_seed():
    manifest, classes, digest = load_split_manifest()

    assert manifest["seed"] == 42
    assert manifest["classes"] == [item["class_name"] for item in classes]
    assert len(digest) == 64


def test_evaluation_metrics_are_calculated_from_predictions():
    _, classes = load_class_map()

    metrics = compute_metrics(
        "mobilenetv2",
        labels=[0, 1],
        predictions=[0, 2],
        latencies_ms=[10.0, 20.0],
        classes=classes,
        image_size=224,
        split_sha256="a" * 64,
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["inference_latency_ms_per_image"] == pytest.approx(15.0)
    assert len(metrics["confusion_matrix"]) == 5
    assert metrics["confusion_matrix"][0][0] == 1
    assert metrics["confusion_matrix"][1][2] == 1


def test_yolo_model_weights_are_distinct():
    assert ALLOWED_MODELS == {
        "yolov8": "yolov8n-cls.pt",
        "yolo26": "yolo26n-cls.pt",
    }


def test_yolo_dataset_is_reused_only_for_matching_split_hash(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    source = project_root / "dataset" / "raw" / "fish" / "fish.png"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    results_dir = tmp_path / "results"
    copied = []

    class PreparedImage:
        def save(self, destination):
            destination.write_bytes(b"prepared")
            copied.append(destination)

    monkeypatch.setattr(train_yolo, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(train_yolo, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(train_yolo, "prepare_yolo_image", lambda _source: PreparedImage())
    manifest = {
        "entries": [
            {
                "split": "train",
                "class_name": "fish",
                "path": "dataset/raw/fish/fish.png",
            }
        ]
    }

    dataset_dir = train_yolo.prepare_yolo_dataset(manifest, ["fish"], "a" * 64)
    assert (dataset_dir / ".split_sha256").read_text(encoding="ascii").strip() == "a" * 64
    assert len(copied) == 1

    assert train_yolo.prepare_yolo_dataset(manifest, ["fish"], "a" * 64) == dataset_dir
    assert len(copied) == 1

    train_yolo.prepare_yolo_dataset(manifest, ["fish"], "b" * 64)
    assert len(copied) == 2
    assert (dataset_dir / ".split_sha256").read_text(encoding="ascii").strip() == "b" * 64


@pytest.mark.slow
def test_evaluation_writes_real_metrics_and_png_artifacts(tmp_path, monkeypatch):
    _, classes = load_class_map()
    metrics = compute_metrics(
        "mobilenetv2",
        labels=[0, 1],
        predictions=[0, 2],
        latencies_ms=[10.0, 20.0],
        classes=classes,
        image_size=224,
        split_sha256="b" * 64,
    )
    confusion_dir = tmp_path / "confusion"
    graphs_dir = tmp_path / "graphs"
    metrics_dir = tmp_path / "metrics"
    for path in (confusion_dir, graphs_dir, metrics_dir):
        path.mkdir()
    monkeypatch.setattr("training.evaluate.CONFUSION_DIR", confusion_dir)
    monkeypatch.setattr("training.evaluate.GRAPHS_DIR", graphs_dir)
    monkeypatch.setattr("training.evaluate.METRICS_DIR", metrics_dir)

    save_metric_artifacts([metrics], classes)

    assert (confusion_dir / "mobilenetv2.png").is_file()
    assert (graphs_dir / "mobilenetv2_metrics.png").is_file()
    saved = json.loads((metrics_dir / "mobilenetv2.json").read_text(encoding="utf-8"))
    assert saved["accuracy"] == pytest.approx(0.5)
