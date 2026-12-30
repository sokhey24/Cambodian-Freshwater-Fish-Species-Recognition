import builtins
from pathlib import Path

import pytest

from backend.app.ml.mobilenetv2_predictor import MobileNetV2Predictor
from backend.app.ml.registry import ModelRegistry


def test_mobilenet_predictor_retains_missing_module_name(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    predictor = MobileNetV2Predictor("mobilenetv2", str(checkpoint))
    original_import = builtins.__import__

    def missing_torch(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_torch)

    assert predictor.load() is False
    assert predictor.last_error == (
        "Missing package 'torch' in current Python environment."
    )
    assert predictor.load_error == predictor.last_error


def test_registry_reports_missing_package_for_checkpoint(monkeypatch, tmp_path: Path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    monkeypatch.setattr(
        ModelRegistry,
        "_find_checkpoint",
        staticmethod(
            lambda model_dir: checkpoint if model_dir.name == "mobilenetv2" else None
        ),
    )
    monkeypatch.setattr(
        "backend.app.ml.registry.importlib.util.find_spec",
        lambda package: None if package == "torch" else object(),
    )

    registry = ModelRegistry()
    registry.load_models()

    assert registry.get("mobilenetv2").load_error == (
        "Missing package 'torch' in current Python environment."
    )
    with pytest.raises(RuntimeError, match="Missing package 'torch'"):
        registry.reload_model("mobilenetv2")
    assert registry.list_models()[0]["error"] == (
        "Missing package 'torch' in current Python environment."
    )
