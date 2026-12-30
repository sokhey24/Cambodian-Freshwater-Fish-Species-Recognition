"""Evaluate trained classifiers on the exact frozen test split."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "app"))
from common import (  # noqa: E402
    CONFUSION_DIR,
    GRAPHS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_dirs,
    load_split_manifest,
)
from utils.preprocessing import prepare_yolo_image, preprocess_mobilenetv2  # noqa: E402

MODEL_IDS = ("mobilenetv2", "yolov8", "yolo26")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate classifiers on the frozen test split")
    parser.add_argument(
        "--model",
        choices=("all", *MODEL_IDS),
        default="all",
        help="Evaluate all models by default, or select one model",
    )
    parser.add_argument("--img-size", type=int, default=None, dest="img_size")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on PyTorch")
    return parser.parse_args()


def select_device(torch, requested: str):
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is false.")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _validate_metadata(metadata: dict, model_id: str, classes: list[dict], split_sha256: str):
    expected_names = [item["class_name"] for item in classes]
    expected_map = {item["class_name"]: item["class_id"] for item in classes}
    if (
        metadata.get("model_id") != model_id
        or metadata.get("class_names") != expected_names
        or metadata.get("class_to_idx") != expected_map
        or metadata.get("num_classes", len(expected_names)) != len(expected_names)
        or metadata.get("split_manifest_sha256") != split_sha256
    ):
        raise ValueError(
            f"{model_id} checkpoint metadata does not match the approved classes "
            "or frozen split manifest."
        )


def evaluate_mobilenetv2(
    entries: list[dict],
    classes: list[dict],
    split_sha256: str,
    requested_size: int | None,
    device,
    amp_enabled: bool,
):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v2

    checkpoint_path = MODELS_DIR / "mobilenetv2" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"MobileNetV2 checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_names = [item["class_name"] for item in classes]
    class_to_idx = {item["class_name"]: item["class_id"] for item in classes}
    if (
        checkpoint.get("model_id") != "mobilenetv2"
        or checkpoint.get("class_names") != class_names
        or checkpoint.get("class_to_idx") != class_to_idx
        or checkpoint.get("num_classes") != len(class_names)
        or checkpoint.get("split_manifest_sha256") != split_sha256
    ):
        raise ValueError(
            "MobileNetV2 checkpoint metadata does not match the approved class map "
            "or frozen split manifest."
        )

    image_size = requested_size or checkpoint.get("image_size", 224)
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device).eval()

    torch_device_type = device.type
    warmup = torch.zeros((1, 3, image_size, image_size), device=device)
    with torch.inference_mode(), torch.amp.autocast(
        device_type=torch_device_type,
        enabled=amp_enabled,
    ):
        model(warmup)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    labels = []
    predictions = []
    latencies_ms = []
    for entry in entries:
        image_path = Path(entry["path"])
        if not image_path.is_absolute():
            image_path = MODELS_DIR.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Test image not found: {image_path}")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        image = preprocess_mobilenetv2(
            image_path,
            size=(image_size, image_size),
        ).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=torch_device_type,
            enabled=amp_enabled,
        ):
            logits = model(image)
            prediction = int(logits.argmax(dim=1).item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        labels.append(int(entry["class_id"]))
        predictions.append(prediction)

    return labels, predictions, latencies_ms, image_size


def evaluate_yolo(
    entries: list[dict],
    model_id: str,
    classes: list[dict],
    split_sha256: str,
    requested_size: int | None,
    device,
):
    import torch

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required to evaluate YOLO models.") from exc

    model_dir = MODELS_DIR / model_id
    checkpoint_path = model_dir / "best.pt"
    metadata_path = model_dir / "training_metadata.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{model_id} checkpoint not found: {checkpoint_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"{model_id} training metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    _validate_metadata(metadata, model_id, classes, split_sha256)
    image_size = requested_size or metadata.get("image_size", 224)
    model = YOLO(str(checkpoint_path))
    model_names = model.names
    ordered_names = [
        model_names[index] for index in range(len(classes))
    ] if isinstance(model_names, dict) else list(model_names)
    expected_names = [item["class_name"] for item in classes]
    if ordered_names != expected_names:
        raise ValueError(f"{model_id} checkpoint class ordering does not match class_map.json.")

    device_arg = "0" if device.type == "cuda" else "cpu"
    first_image = Path(entries[0]["path"])
    if not first_image.is_absolute():
        first_image = MODELS_DIR.parent / first_image
    model.predict(
        source=prepare_yolo_image(
            first_image,
        ),
        imgsz=image_size,
        device=device_arg,
        verbose=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    labels = []
    predictions = []
    latencies_ms = []
    for entry in entries:
        image_path = Path(entry["path"])
        if not image_path.is_absolute():
            image_path = MODELS_DIR.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Test image not found: {image_path}")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        result = model.predict(
            source=prepare_yolo_image(
                image_path,
            ),
            imgsz=image_size,
            device=device_arg,
            verbose=False,
        )[0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if result.probs is None:
            raise ValueError(f"{model_id} did not return classification probabilities for {image_path}.")
        predictions.append(int(result.probs.top1))
        labels.append(int(entry["class_id"]))
        latencies_ms.append((time.perf_counter() - started) * 1000)

    return labels, predictions, latencies_ms, image_size


def compute_metrics(
    model_id: str,
    labels: list[int],
    predictions: list[int],
    latencies_ms: list[float],
    classes: list[dict],
    image_size: int,
    split_sha256: str,
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    class_names = [item["class_name"] for item in classes]
    class_ids = list(range(len(class_names)))
    return {
        "model_id": model_id,
        "test_split": "test",
        "test_split_sha256": split_sha256,
        "test_samples": len(labels),
        "image_size": image_size,
        "metric_average": "macro",
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "f1_score": float(
            f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "inference_latency_ms_per_image": float(np.mean(latencies_ms)),
        "inference_latency_p95_ms_per_image": float(np.percentile(latencies_ms, 95)),
        "latency_scope": (
            "Per-image end-to-end: image read/preprocessing plus model inference; "
            "YOLO also includes its postprocessing."
        ),
        "per_class_report": classification_report(
            labels,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=class_ids,
        ).tolist(),
    }


def save_metric_artifacts(metrics_by_model: list[dict], classes: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_names = [item["class_name"] for item in classes]
    metric_names = ("accuracy", "precision", "recall", "f1_score")
    for metrics in metrics_by_model:
        model_id = metrics["model_id"]
        matrix = np.asarray(metrics["confusion_matrix"])
        figure, axis = plt.subplots(figsize=(8, 6))
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
        figure.colorbar(image, ax=axis)
        axis.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted",
            ylabel="Actual",
            title=f"Confusion Matrix - {model_id}",
        )
        plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        midpoint = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:d}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > midpoint else "black",
                )
        figure.tight_layout()
        figure.savefig(CONFUSION_DIR / f"{model_id}.png", dpi=150)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(7, 4))
        values = [metrics[name] for name in metric_names]
        axis.bar(("Accuracy", "Precision", "Recall", "F1"), values)
        axis.set_ylim(0, 1)
        axis.set_title(f"{model_id} - Test Metrics")
        for index, value in enumerate(values):
            axis.text(index, min(value + 0.02, 0.98), f"{value:.3f}", ha="center")
        figure.tight_layout()
        figure.savefig(GRAPHS_DIR / f"{model_id}_metrics.png", dpi=150)
        plt.close(figure)

        (METRICS_DIR / f"{model_id}.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )

    if len(metrics_by_model) > 1:
        figure, axis = plt.subplots(figsize=(9, 5))
        positions = np.arange(len(metric_names))
        width = 0.8 / len(metrics_by_model)
        for index, metrics in enumerate(metrics_by_model):
            values = [metrics[name] for name in metric_names]
            axis.bar(
                positions + index * width,
                values,
                width,
                label=metrics["model_id"],
            )
        axis.set(
            xticks=positions + width * (len(metrics_by_model) - 1) / 2,
            xticklabels=("Accuracy", "Precision", "Recall", "F1"),
            ylim=(0, 1),
            title="Frozen Test Split - Model Comparison",
        )
        axis.legend()
        figure.tight_layout()
        figure.savefig(GRAPHS_DIR / "model_comparison.png", dpi=150)
        plt.close(figure)


def main() -> int:
    args = parse_args()
    if args.img_size is not None and args.img_size < 1:
        print("[ERROR] Image size must be a positive integer.")
        return 1

    ensure_dirs()
    try:
        split_manifest, classes, split_sha256 = load_split_manifest()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    test_entries = [entry for entry in split_manifest["entries"] if entry["split"] == "test"]
    if not test_entries:
        print("[ERROR] No test entries in split_manifest.json; no metrics were produced.")
        return 1
    model_ids = MODEL_IDS if args.model == "all" else (args.model,)

    missing_paths = [
        entry["path"]
        for entry in test_entries
        if not (MODELS_DIR.parent / entry["path"]).is_file()
    ]
    if missing_paths:
        print(f"[ERROR] Frozen test split refers to missing image(s): {', '.join(missing_paths[:5])}")
        return 1

    try:
        import torch

        device = select_device(torch, args.device)
    except (ImportError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    evaluators = {
        "mobilenetv2": lambda: evaluate_mobilenetv2(
            test_entries,
            classes,
            split_sha256,
            args.img_size,
            device,
            args.amp,
        ),
        "yolov8": lambda: evaluate_yolo(
            test_entries,
            "yolov8",
            classes,
            split_sha256,
            args.img_size,
            device,
        ),
        "yolo26": lambda: evaluate_yolo(
            test_entries,
            "yolo26",
            classes,
            split_sha256,
            args.img_size,
            device,
        ),
    }

    try:
        metrics_by_model = []
        for model_id in model_ids:
            labels, predictions, latencies, image_size = evaluators[model_id]()
            metrics = compute_metrics(
                model_id,
                labels,
                predictions,
                latencies,
                classes,
                image_size,
                split_sha256,
            )
            metrics_by_model.append(metrics)
            print(
                f"[INFO] {model_id}: accuracy={metrics['accuracy']:.4f}, "
                f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
                f"f1={metrics['f1_score']:.4f}, "
                f"latency={metrics['inference_latency_ms_per_image']:.2f} ms/image"
            )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[ERROR] Evaluation failed: {exc}")
        return 1

    save_metric_artifacts(metrics_by_model, classes)
    print(
        f"[DONE] Evaluated {len(test_entries)} frozen test images on "
        f"{len(metrics_by_model)} model(s); split sha256={split_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
