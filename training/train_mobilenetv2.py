"""Train a five-class MobileNetV2 model with PyTorch and Torchvision."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "app"))
from common import (  # noqa: E402
    GLOBAL_SEED,
    MODELS_DIR,
    PROJECT_ROOT,
    ensure_dirs,
    load_split_manifest,
    set_global_seed,
)
from utils.preprocessing import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    preprocess_mobilenetv2,
)


class SplitImageDataset:
    """Load split-manifest entries through the shared RGB preprocessing pipeline."""

    def __init__(self, entries: list[dict], image_size: int) -> None:
        self.entries = entries
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        entry = self.entries[index]
        image_path = PROJECT_ROOT / entry["path"]
        image = preprocess_mobilenetv2(
            image_path,
            size=(self.image_size, self.image_size),
        )
        return image, int(entry["class_id"])


def parse_args():
    parser = argparse.ArgumentParser(description="Train the PyTorch MobileNetV2 classifier")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    parser.add_argument("--img-size", type=int, default=224, dest="img_size")
    parser.add_argument("--amp", action="store_true", help="Enable torch.amp mixed precision")
    parser.add_argument("--seed", type=int, default=GLOBAL_SEED)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device selection; auto uses CUDA when available",
    )
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="Batches prefetched by each worker when workers are enabled",
    )
    return parser.parse_args()


def select_device(torch, requested: str):
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is false.")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def run_epoch(
    torch,
    model,
    loader,
    criterion,
    device,
    amp_enabled: bool,
    optimizer=None,
    scaler=None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        if is_training:
            optimizer.zero_grad(set_to_none=True)

        grad_context = torch.enable_grad if is_training else torch.inference_mode
        with grad_context():
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = labels.size(0)
        total_loss += loss.detach().item() * batch_size
        total_correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot calculate epoch metrics for an empty data loader.")
    return total_loss / total_samples, total_correct / total_samples


def main() -> int:
    args = parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.img_size < 1
        or args.workers < 0
        or args.prefetch_factor < 1
    ):
        print(
            "[ERROR] epochs, batch size, image size, and prefetch factor must be positive; "
            "workers cannot be negative."
        )
        return 1

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    except ImportError as exc:
        print(f"[ERROR] PyTorch and Torchvision are required: {exc}")
        return 1

    try:
        device = select_device(torch, args.device)
        split_manifest, classes, split_sha256 = load_split_manifest()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    class_names = [item["class_name"] for item in classes]
    class_to_idx = {item["class_name"]: item["class_id"] for item in classes}
    train_entries = [entry for entry in split_manifest["entries"] if entry["split"] == "train"]
    val_entries = [entry for entry in split_manifest["entries"] if entry["split"] == "val"]

    if not train_entries or not val_entries:
        print("[ERROR] Training requires non-empty train and validation splits.")
        return 1

    missing_paths = [
        entry["path"]
        for entry in split_manifest["entries"]
        if not (PROJECT_ROOT / entry["path"]).is_file()
    ]
    if missing_paths:
        print(f"[ERROR] Split manifest refers to missing image(s): {', '.join(missing_paths[:5])}")
        return 1

    set_global_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    ensure_dirs()
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(
        SplitImageDataset(train_entries, args.img_size),
        batch_size=args.batch_size,
        shuffle=True,
        **loader_options,
    )
    val_loader = DataLoader(
        SplitImageDataset(val_entries, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )

    print(
        f"[INFO] MobileNetV2: {len(train_entries)} train, {len(val_entries)} val, "
        f"{len(class_names)} classes, device={device}, amp={args.amp}"
    )

    try:
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
        model = model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=args.amp and device.type == "cuda",
        )

        output_dir = MODELS_DIR / "mobilenetv2"
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "best.pt"
        best_val_accuracy = -1.0

        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = run_epoch(
                torch,
                model,
                train_loader,
                criterion,
                device,
                args.amp,
                optimizer=optimizer,
                scaler=scaler,
            )
            val_loss, val_accuracy = run_epoch(
                torch,
                model,
                val_loader,
                criterion,
                device,
                args.amp,
            )
            print(
                f"[EPOCH {epoch}/{args.epochs}] "
                f"train_loss={train_loss:.4f} train_accuracy={train_accuracy:.4f} "
                f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}"
            )

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(
                    {
                        "format_version": 1,
                        "model_id": "mobilenetv2",
                        "model_state_dict": {
                            name: value.detach().cpu()
                            for name, value in model.state_dict().items()
                        },
                        "class_names": class_names,
                        "class_to_idx": class_to_idx,
                        "num_classes": len(class_names),
                        "image_size": args.img_size,
                        "normalization": {
                            "mean": IMAGENET_MEAN,
                            "std": IMAGENET_STD,
                        },
                        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT",
                        "seed": args.seed,
                        "epoch": epoch,
                        "validation_accuracy": best_val_accuracy,
                        "split_manifest_sha256": split_sha256,
                    },
                    checkpoint_path,
                )
                (output_dir / "class_names.json").write_text(
                    json.dumps(class_names, indent=2),
                    encoding="utf-8",
                )
                print(f"[INFO] Saved best checkpoint: {checkpoint_path}")

    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ERROR] CUDA out of memory while training MobileNetV2.")
        print("[RECOMMENDATION] Retry with --batch-size 8 or 4 and enable --amp.")
        return 1

    print(f"[DONE] Best checkpoint saved to: {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
