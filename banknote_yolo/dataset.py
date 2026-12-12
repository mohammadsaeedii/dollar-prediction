from __future__ import annotations

from collections import Counter
import hashlib
from PIL import Image
from dataclasses import dataclass
from pathlib import Path

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetInfo:
    config: dict
    root: Path
    image_counts: dict[str, int]
    box_counts: Counter[int]
    missing_labels: dict[str, int]


def _names(config: dict) -> dict[int, str]:
    raw = config.get("names")
    if isinstance(raw, list):
        names = dict(enumerate(raw))
    elif isinstance(raw, dict):
        try:
            names = {int(key): value for key, value in raw.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("Class IDs in names must be integers.") from exc
    else:
        raise ValueError("data.yaml must contain a names list or mapping.")
    if not names or sorted(names) != list(range(len(names))):
        raise ValueError("Class IDs must be consecutive, starting at 0.")
    if any(not isinstance(value, str) or not value.strip() for value in names.values()):
        raise ValueError("Every class name must be a nonempty string.")
    return names


def _check_label(label: Path, class_count: int, counts: Counter[int]) -> None:
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 'class x_center y_center width height'.")
        try:
            class_id = int(fields[0])
            x, y, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"{label}:{line_number}: invalid number.") from exc
        if not 0 <= class_id < class_count:
            raise ValueError(f"{label}:{line_number}: class {class_id} is not in data.yaml.")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label}:{line_number}: coordinates must be normalized to 0..1.")
        if x - width / 2 < -1e-3 or x + width / 2 > 1.001 or y - height / 2 < -1e-3 or y + height / 2 > 1.001:
            raise ValueError(f"{label}:{line_number}: box extends outside the image.")
        counts[class_id] += 1


def validate_dataset(data_file: Path) -> DatasetInfo:
    data_file = data_file.resolve()
    if not data_file.is_file():
        raise ValueError(f"Dataset config does not exist: {data_file}")
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("data.yaml must be a YAML mapping.")
    names = _names(config)
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = data_file.parent / root
    root = root.resolve()
    counts: Counter[int] = Counter()
    image_counts: dict[str, int] = {}
    missing_labels: dict[str, int] = {}

    seen_images = {}
    for split in ("train", "val", "test") if config.get("test") else ("train", "val"):
        relative = config.get(split)
        if not isinstance(relative, str):
            raise ValueError(f"data.yaml must contain a {split} image directory.")
        image_dir = (root / relative).resolve()
        if not image_dir.is_relative_to(root) or not image_dir.is_dir():
            raise ValueError(f"Missing or invalid {split} image directory: {image_dir}")
        images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"No images found in {image_dir}")
        image_counts[split] = len(images)
        missing_labels[split] = 0
        split_boxes = 0
        for image in images:
            try:
                with Image.open(image) as opened:
                    opened.verify()
            except Exception as exc:
                raise ValueError(f"Unreadable image: {image}") from exc
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            previous = seen_images.get(digest)
            if previous is not None and previous[0] != split:
                raise ValueError(f"Duplicate image across splits: {previous[1]} and {image}")
            seen_images[digest] = (split, image)
            relative_image = image.relative_to(image_dir)
            label = root / "labels" / split / relative_image.with_suffix(".txt")
            if not label.is_file():
                missing_labels[split] += 1
                continue  # A missing label is valid for a negative image.
            before = sum(counts.values())
            _check_label(label, len(names), counts)
            split_boxes += sum(counts.values()) - before
        if split_boxes == 0:
            raise ValueError(f"No annotated boxes found in the {split} split.")

    config["names"] = names
    config["path"] = str(root)
    return DatasetInfo(config, root, image_counts, counts, missing_labels)
