import argparse
import json
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO OBB model from a Roboflow dataset.")
    parser.add_argument(
        "--data-dir",
        default="MRI Brain.yolov8-obb",
        help="Roboflow YOLOv8-OBB dataset directory.",
    )
    parser.add_argument(
        "--data-yaml",
        default=None,
        help="Optional Roboflow data.yaml path. Defaults to <data-dir>/data.yaml.",
    )
    parser.add_argument("--model", default="yolov8n-obb.pt", help="Ultralytics OBB model or checkpoint.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default=None, help="Example: 0, cpu, cuda:0. Defaults to Ultralytics auto.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/obb")
    parser.add_argument("--name", default="mri_brain_obb")
    parser.add_argument("--output", default="app/models/obb/best.pt")
    parser.add_argument("--metrics-output", default="app/models/obb/metrics.json")
    parser.add_argument("--skip-val", action="store_true", help="Skip validation metrics export after training.")
    parser.add_argument("--validate-only", action="store_true", help="Only export validation metrics for --output.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow reusing an existing run directory.")
    return parser.parse_args()


def read_class_names(data_yaml: Path) -> list[str]:
    """Read the simple Roboflow names block without requiring PyYAML at startup."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    names: list[str] = []
    in_names = False
    for raw_line in data_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("names:"):
            in_names = True
            after_colon = line.split(":", 1)[1].strip()
            if after_colon.startswith("[") and after_colon.endswith("]"):
                return [item.strip().strip("'\"") for item in after_colon[1:-1].split(",") if item.strip()]
            continue
        if in_names:
            if ":" not in line:
                continue
            index_text, name = line.split(":", 1)
            if not index_text.strip().isdigit():
                break
            names.append(name.strip().strip("'\""))

    if not names:
        raise ValueError(f"No class names found in {data_yaml}")
    return names


def paired_images(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {labels_dir}")

    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))

    if not pairs:
        raise ValueError(f"No image/label pairs found under {images_dir} and {labels_dir}")
    return pairs


def validate_obb_labels(pairs: list[tuple[Path, Path]]) -> None:
    for _, label_path in pairs:
        for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            values = line.split()
            if len(values) != 9:
                raise ValueError(
                    f"Invalid OBB label at {label_path}:{line_number}. "
                    "Expected: class x1 y1 x2 y2 x3 y3 x4 y4"
                )
            int(values[0])
            for value in values[1:]:
                float(value)


def copy_pair(pair: tuple[Path, Path], images_dir: Path, labels_dir: Path) -> None:
    image_path, label_path = pair
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, images_dir / image_path.name)
    shutil.copy2(label_path, labels_dir / label_path.name)


def prepare_dataset(data_dir: Path, source_yaml: Path, val_ratio: float, seed: int) -> Path:
    names = read_class_names(source_yaml)
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    valid_images = data_dir / "valid" / "images"
    valid_labels = data_dir / "valid" / "labels"

    train_pairs = paired_images(train_images, train_labels)
    validate_obb_labels(train_pairs)

    if valid_images.exists() and valid_labels.exists() and paired_images(valid_images, valid_labels):
        yaml_path = data_dir / "_generated" / "data_obb.yaml"
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        write_data_yaml(yaml_path, data_dir, "train/images", "valid/images", names)
        return yaml_path

    if not 0.0 < val_ratio < 0.5:
        raise ValueError("--val-ratio must be greater than 0 and less than 0.5 when valid/ is missing.")

    generated_root = data_dir / "_generated" / "split"
    if generated_root.exists():
        shutil.rmtree(generated_root)

    shuffled = train_pairs[:]
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_ratio))
    val_pairs = shuffled[:val_count]
    split_train_pairs = shuffled[val_count:]
    if not split_train_pairs:
        raise ValueError("Not enough labeled images to create a train/valid split.")

    for pair in split_train_pairs:
        copy_pair(pair, generated_root / "train" / "images", generated_root / "train" / "labels")
    for pair in val_pairs:
        copy_pair(pair, generated_root / "valid" / "images", generated_root / "valid" / "labels")

    yaml_path = data_dir / "_generated" / "data_obb.yaml"
    write_data_yaml(yaml_path, generated_root, "train/images", "valid/images", names)
    print(f"Created train/valid split: train={len(split_train_pairs)}, valid={len(val_pairs)}")
    return yaml_path


def write_data_yaml(yaml_path: Path, root: Path, train: str, val: str, names: list[str]) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    names_block = "\n".join(f"  {index}: {name}" for index, name in enumerate(names))
    yaml_path.write_text(
        f"path: {root.resolve().as_posix()}\n"
        f"train: {train}\n"
        f"val: {val}\n"
        "names:\n"
        f"{names_block}\n",
        encoding="utf-8",
    )


def _metric_value(results_dict: dict[str, float], *candidates: str) -> float:
    for key in candidates:
        if key in results_dict:
            return float(results_dict[key])

    for key, value in results_dict.items():
        normalized_key = key.lower().replace("_", "").replace("-", "")
        for candidate in candidates:
            normalized_candidate = candidate.lower().replace("_", "").replace("-", "")
            if normalized_candidate in normalized_key:
                return float(value)
    return 0.0


def export_metrics(model_path: Path, train_yaml: Path, args: argparse.Namespace) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    val_kwargs = {
        "data": str(train_yaml),
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "workers": args.workers,
        "task": "obb",
    }
    if args.device:
        val_kwargs["device"] = args.device

    validation = model.val(**val_kwargs)
    results_dict = {key: float(value) for key, value in validation.results_dict.items()}
    precision = _metric_value(results_dict, "metrics/precision(B)", "precision")
    recall = _metric_value(results_dict, "metrics/recall(B)", "recall")
    map50 = _metric_value(results_dict, "metrics/mAP50(B)", "map50")
    map50_95 = _metric_value(results_dict, "metrics/mAP50-95(B)", "map50_95", "map5095")
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0

    metrics = {
        "model": str(model_path.resolve()),
        "data": str(train_yaml.resolve()),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "raw": {key: round(value, 6) for key, value in sorted(results_dict.items())},
    }

    output_path = Path(args.metrics_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return output_path.resolve()


def train(args: argparse.Namespace) -> tuple[Path, Path | None]:
    from ultralytics import YOLO

    data_dir = Path(args.data_dir).resolve()
    source_yaml = Path(args.data_yaml).resolve() if args.data_yaml else data_dir / "data.yaml"
    train_yaml = prepare_dataset(data_dir, source_yaml, args.val_ratio, args.seed)

    if args.validate_only:
        model_path = Path(args.output).resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Cannot validate because model was not found: {model_path}")
        return model_path, export_metrics(model_path, train_yaml, args)

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(train_yaml),
        "epochs": args.epochs,
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "seed": args.seed,
        "task": "obb",
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Training finished, but best checkpoint was not found: {best_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, output_path)
    resolved_output = output_path.resolve()

    metrics_path = None
    if not args.skip_val:
        metrics_path = export_metrics(resolved_output, train_yaml, args)
    return resolved_output, metrics_path


def main() -> None:
    args = parse_args()
    output_path, metrics_path = train(args)
    print(f"Saved best OBB checkpoint to {output_path}")
    if metrics_path:
        print(f"Saved OBB evaluation metrics to {metrics_path}")


if __name__ == "__main__":
    main()
