"""YOLOv8 / YOLO26 classification training (ultralytics).

Usage:
    python training/train_yolo.py --model yolo26 --epochs 10 --batch-size 16 --img-size 224 --amp --seed 42
    python training/train_yolo.py --model yolov8 --epochs 10 --batch-size 16 --img-size 224 --amp --seed 42

Reads class mapping from dataset/metadata/class_map.json.
Saves best checkpoint to models/<model_id>/best.pt.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "app"))
from common import (  # noqa: E402
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    load_split_manifest,
    set_global_seed,
    ensure_dirs,
)
from utils.preprocessing import prepare_yolo_image  # noqa: E402

ALLOWED_MODELS = {"yolov8": "yolov8n-cls.pt", "yolo26": "yolo26n-cls.pt"}


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO classifier (ultralytics)")
    p.add_argument("--model", required=True, choices=sorted(ALLOWED_MODELS), help="yolov8 or yolo26")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--img-size", type=int, default=224, dest="img_size")
    p.add_argument("--amp", action="store_true", help="Enable mixed precision (AMP)")
    p.add_argument(
        "--fast",
        action="store_true",
        help="Disable extra Ultralytics training plots for quick smoke tests",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def prepare_yolo_dataset(split_manifest, class_names, split_manifest_sha256):
    """Write the split into an ImageFolder-style dir for ultralytics classification.

    Returns the root dir path containing train/val/test subdirs.
    """
    import shutil

    yolo_root = RESULTS_DIR / "yolo_dataset"
    marker_path = yolo_root / ".split_sha256"
    if yolo_root.exists():
        try:
            marker_matches = (
                marker_path.read_text(encoding="ascii").strip()
                == split_manifest_sha256
            )
        except OSError:
            marker_matches = False

        entries_exist = marker_matches and all(
            (
                yolo_root
                / entry["split"]
                / entry["class_name"]
                / Path(entry["path"]).name
            ).is_file()
            for entry in split_manifest["entries"]
        )
        if entries_exist:
            print(f"[INFO] Reusing YOLO dataset for split {split_manifest_sha256}")
            return yolo_root
        shutil.rmtree(yolo_root)
    yolo_root.mkdir(parents=True, exist_ok=True)

    split_dirs = {}
    for split in ("train", "val", "test"):
        for cls in class_names:
            (yolo_root / split / cls).mkdir(parents=True, exist_ok=True)
        split_dirs[split] = yolo_root / split

    copied_paths = set()
    for entry in split_manifest["entries"]:
        split = entry["split"]
        src = PROJECT_ROOT / entry["path"]
        cls = entry["class_name"]
        if not src.is_file():
            raise FileNotFoundError(f"Split manifest source image not found: {src}")
        dst = split_dirs[split] / cls / Path(entry["path"]).name
        if dst in copied_paths:
            raise ValueError(f"Two split entries map to the same YOLO destination: {dst}")
        prepare_yolo_image(src).save(dst)
        copied_paths.add(dst)
    if len(copied_paths) != len(split_manifest["entries"]):
        raise ValueError("YOLO dataset preparation did not copy every manifest entry.")
    marker_path.write_text(f"{split_manifest_sha256}\n", encoding="ascii")
    print(f"[INFO] YOLO dataset prepared: {len(copied_paths)} images copied to {yolo_root}")
    return yolo_root


def _ordered_class_names(model_names):
    if isinstance(model_names, dict):
        try:
            return [model_names[index] for index in range(len(model_names))]
        except KeyError:
            return []
    if isinstance(model_names, (list, tuple)):
        return list(model_names)
    return []


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.img_size < 1:
        print("[ERROR] epochs, batch size, and image size must be positive.")
        return 1
    set_global_seed(args.seed)
    ensure_dirs()

    try:
        split_manifest, classes, split_sha256 = load_split_manifest()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    class_names = [c["class_name"] for c in classes]
    train_entries = [e for e in split_manifest["entries"] if e["split"] == "train"]
    val_entries = [e for e in split_manifest["entries"] if e["split"] == "val"]
    test_entries = [e for e in split_manifest["entries"] if e["split"] == "test"]
    if not train_entries or not val_entries or not test_entries:
        print("[ERROR] YOLO training requires non-empty train, validation, and test splits.")
        return 1

    print(f"[INFO] YOLO ({args.model}) training: {len(train_entries)} train, {len(val_entries)} val, {len(class_names)} classes")

    try:
        import torch
    except ImportError as exc:
        print(f"[ERROR] PyTorch is not installed: {exc}")
        return 1
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics is not installed. Run: pip install -r requirements-training.txt")
        return 1

    data_root = prepare_yolo_dataset(split_manifest, class_names, split_sha256)
    for cache in data_root.rglob("*.cache"):
        cache.unlink(missing_ok=True)

    model = YOLO(ALLOWED_MODELS[args.model])

    try:
        model.train(
            data=str(data_root),
            epochs=args.epochs,
            batch=args.batch_size,
            imgsz=args.img_size,
            seed=args.seed,
            amp=args.amp,
            project=str(MODELS_DIR / args.model),
            name="train",
            exist_ok=False,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=2,
            plots=not args.fast,
            save=True,
            verbose=True,
        )
    except Exception as exc:
        msg = str(exc)
        if "out of memory" in msg.lower() or "oom" in msg.lower() or "ResourceExhausted" in msg:
            print("\n[ERROR] CUDA OutOfMemoryError detected during training.")
            print(f"[RECOMMENDATION] Reduce --batch-size (current: {args.batch_size}). Try 8 or 4.")
            print(f"[RECOMMENDATION] Also consider --img-size 192 or --amp.")
            return 1
        print(f"[ERROR] Training failed: {exc}")
        return 1

    trained_class_names = _ordered_class_names(getattr(model, "names", None))
    if trained_class_names != class_names:
        print("[ERROR] Trained model class names do not match class_map.json order.")
        print(f"[ERROR] Expected: {class_names}")
        print(f"[ERROR] Received: {trained_class_names}")
        return 1

    # Copy best checkpoint to canonical location.
    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    out_dir = MODELS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    if not best_pt.is_file():
        print(f"[ERROR] best.pt was not produced at {best_pt}.")
        return 1

    import shutil

    canonical_checkpoint = out_dir / "best.pt"
    shutil.copy2(best_pt, canonical_checkpoint)

    (out_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    (out_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "model_id": args.model,
                "class_names": class_names,
                "class_to_idx": {
                    item["class_name"]: item["class_id"] for item in classes
                },
                "num_classes": len(class_names),
                "seed": args.seed,
                "image_size": args.img_size,
                "split_manifest_sha256": split_sha256,
                "checkpoint": str(canonical_checkpoint),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] Best checkpoint saved to: {canonical_checkpoint}")
    print(f"[DONE] Class mapping saved to: {out_dir / 'training_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
