"""Download attributed Iranian banknote images and build a YOLO demo dataset."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import yaml
from PIL import Image, ImageDraw, ImageEnhance


REPO = "Soroushcro/banknote-detector"
BASE = Path(__file__).resolve().parents[1] / "data/banknotes"
AMOUNTS = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 500000]
SEED = 20261102


def download_one(item: dict, target: Path) -> Path:
    if target.is_file() and target.stat().st_size == item["size"]:
        return target
    response = requests.get(item["download_url"], timeout=120)
    response.raise_for_status()
    if len(response.content) != item["size"]:
        raise ValueError(f"Incomplete download: {item['name']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_bytes(response.content)
    temporary.replace(target)
    return target


def download_sources(root: Path) -> list[Path]:
    tasks = []
    for split in ("train", "test"):
        response = requests.get(f"https://api.github.com/repos/{REPO}/contents/{split}", timeout=30)
        response.raise_for_status()
        for item in response.json():
            if item["name"].lower().endswith((".jpg", ".jpeg", ".png")):
                tasks.append((item, root / "source" / split / item["name"]))
    files = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_one, item, path) for item, path in tasks]
        for future in as_completed(futures):
            files.append(future.result())
    return sorted(files)


def group_and_split(files: list[Path]) -> dict[str, list[tuple[Path, int]]]:
    groups: dict[int, list[Path]] = defaultdict(list)
    for path in files:
        try:
            amount = int(path.stem.split("_")[0])
        except ValueError as exc:
            raise ValueError(f"Cannot infer denomination from {path.name}") from exc
        if amount not in AMOUNTS:
            raise ValueError(f"Unexpected denomination {amount} in {path.name}")
        groups[amount].append(path)
    if set(groups) != set(AMOUNTS):
        raise ValueError(f"Missing denominations: {set(AMOUNTS) - set(groups)}")
    rng = random.Random(SEED)
    result = {"train": [], "val": []}
    for amount, paths in sorted(groups.items()):
        paths.sort()
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * 0.2))
        result["val"].extend((path, amount) for path in paths[:n_val])
        result["train"].extend((path, amount) for path in paths[n_val:])
    return result


def make_scene(paths: list[tuple[Path, int]], rng: random.Random) -> tuple[Image.Image, list[str]]:
    size = 640
    shade = rng.randint(185, 245)
    scene = Image.new("RGB", (size, size), (shade, shade - rng.randint(0, 12), shade - rng.randint(0, 15)))
    draw = ImageDraw.Draw(scene)
    for _ in range(35):
        x, y = rng.randrange(size), rng.randrange(size)
        tone = max(0, shade - rng.randint(0, 35))
        draw.line((x, y, min(size, x + rng.randrange(10, 170)), min(size, y + rng.randrange(10, 170))),
                  fill=(tone, tone, tone), width=rng.randint(1, 3))
    labels = []
    for path, amount in rng.sample(paths, k=rng.randint(1, min(3, len(paths)))):
        with Image.open(path) as original:
            note = original.convert("RGBA")
        target_width = rng.randint(190, 360)
        note.thumbnail((target_width, 330), Image.Resampling.LANCZOS)
        note = ImageEnhance.Brightness(note).enhance(rng.uniform(0.8, 1.2))
        note = note.rotate(rng.uniform(-25, 25), resample=Image.Resampling.BICUBIC, expand=True)
        # Place each note entirely inside the frame; its alpha channel defines the exact box.
        x = rng.randint(0, size - note.width)
        y = rng.randint(0, size - note.height)
        alpha = note.getchannel("A")
        local_box = alpha.getbbox()
        scene.paste(note, (x, y), note)
        left, top, right, bottom = (x + local_box[0], y + local_box[1],
                                     x + local_box[2], y + local_box[3])
        class_id = AMOUNTS.index(amount)
        labels.append(f"{class_id} {(left + right) / (2 * size):.6f} {(top + bottom) / (2 * size):.6f} "
                      f"{(right - left) / size:.6f} {(bottom - top) / size:.6f}")
    return scene, labels


def build(root: Path, splits: dict[str, list[tuple[Path, int]]], train_scenes: int, val_scenes: int) -> None:
    rng = random.Random(SEED)
    for split, count in (("train", train_scenes), ("val", val_scenes)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            scene, labels = make_scene(splits[split], rng)
            stem = f"public_{index:04d}"
            scene.save(image_dir / f"{stem}.jpg", quality=88)
            (label_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    config = {
        "path": ".", "train": "images/train", "val": "images/val",
        "names": {i: ("iran_cheque" if amount == 500000 else "rial") + f"_{amount}"
                  for i, amount in enumerate(AMOUNTS)},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-scenes", type=int, default=360)
    parser.add_argument("--val-scenes", type=int, default=90)
    args = parser.parse_args()
    if args.train_scenes < 9 or args.val_scenes < 9:
        parser.error("Both scene counts must be at least 9.")
    files = download_sources(BASE)
    clean_files = [path for path in files if path.parent.name == "train"]
    print(f"Downloaded or found {len(files)} source images from {REPO}; using {len(clean_files)} clean reference images")
    splits = group_and_split(clean_files)
    build(BASE, splits, args.train_scenes, args.val_scenes)
    print(f"Created {args.train_scenes} train and {args.val_scenes} validation scenes")
    print("Run: python -m banknote_yolo check-data")


if __name__ == "__main__":
    main()
