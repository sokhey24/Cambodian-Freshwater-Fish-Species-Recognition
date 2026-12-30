import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import train_yolo


@pytest.mark.parametrize("class_order_matches", [True, False])
def test_yolo_training_uses_imagefolder_root_and_validates_class_order(
    monkeypatch,
    tmp_path: Path,
    class_order_matches: bool,
):
    class_names = [
        "anabas_testudineus",
        "barbonymus_gonionotus",
        "channa_micropeltes",
        "channa_striata",
        "pangasianodon_hypophthalmus",
    ]
    classes = [
        {"class_id": class_id, "class_name": class_name}
        for class_id, class_name in enumerate(class_names)
    ]
    split_manifest = {
        "entries": [
            {"split": split, "class_name": class_names[0], "path": f"{split}.jpg"}
            for split in ("train", "val", "test")
        ]
    }
    data_root = tmp_path / "results" / "yolo_dataset"
    cache_file = data_root / "train" / class_names[0] / "train.cache"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text("stale cache", encoding="utf-8")
    models_dir = tmp_path / "models"
    run_dir = models_dir / "yolov8" / "train-run"
    received = {}
    trained_names = {index: name for index, name in enumerate(class_names)}
    if not class_order_matches:
        trained_names[0], trained_names[1] = trained_names[1], trained_names[0]

    class FakeYolo:
        def __init__(self, _model_path):
            self.names = trained_names
            self.trainer = None

        def train(self, **kwargs):
            received.update(kwargs)
            assert not cache_file.exists()
            assert not (data_root / "data.yaml").exists()
            self.trainer = SimpleNamespace(save_dir=str(run_dir))
            weights_dir = run_dir / "weights"
            weights_dir.mkdir(parents=True)
            (weights_dir / "best.pt").write_bytes(b"checkpoint")

    torch_module = types.ModuleType("torch")
    torch_module.cuda = SimpleNamespace(is_available=lambda: False)
    ultralytics_module = types.ModuleType("ultralytics")
    ultralytics_module.YOLO = FakeYolo
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics_module)

    monkeypatch.setattr(
        train_yolo,
        "parse_args",
        lambda: SimpleNamespace(
            model="yolov8",
            epochs=1,
            batch_size=4,
            img_size=160,
            amp=False,
            fast=True,
            seed=42,
        ),
    )
    monkeypatch.setattr(train_yolo, "set_global_seed", lambda _seed: None)
    monkeypatch.setattr(train_yolo, "ensure_dirs", lambda: None)
    monkeypatch.setattr(
        train_yolo,
        "load_split_manifest",
        lambda: (split_manifest, classes, "a" * 64),
    )
    monkeypatch.setattr(train_yolo, "RESULTS_DIR", data_root.parent)
    monkeypatch.setattr(train_yolo, "MODELS_DIR", models_dir)
    monkeypatch.setattr(
        train_yolo,
        "prepare_yolo_dataset",
        lambda *_args: data_root,
    )

    result = train_yolo.main()

    assert received["data"] == str(data_root)
    assert not cache_file.exists()
    canonical_checkpoint = models_dir / "yolov8" / "best.pt"
    if class_order_matches:
        assert result == 0
        assert canonical_checkpoint.is_file()
    else:
        assert result == 1
        assert not canonical_checkpoint.exists()
