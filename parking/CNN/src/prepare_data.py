"""Prepare binary empty/occupied crop datasets from COCO annotations."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import argparse
import json
import logging
import random
import shutil
from collections import defaultdict
from typing import Any

from bootstrap import ensure_project_venv

ensure_project_venv()

import cv2

from config import CLASS_NAMES, DATASET_DIR, SEED, SPLITS, ensure_project_dirs, resolve_raw_dir


LOGGER = logging.getLogger(__name__)
BBOX_PADDING = 10
MAX_EMPTY_ATTEMPTS = 100
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare parking occupancy CNN crops.")
    parser.add_argument("--data", type=str, default=None, help="Path to raw COCO dataset root.")
    return parser.parse_args()


def configure_logging() -> None:
    """Configure console logging for this script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_coco_json(annotation_path: Path) -> dict[str, Any]:
    """Load a COCO annotation JSON file."""
    with annotation_path.open("r", encoding="utf-8") as json_file:
        return json.load(json_file)


def category_name_lookup(coco: dict[str, Any]) -> dict[int, str]:
    """Return a mapping from COCO category id to lowercase category name."""
    return {
        int(category["id"]): str(category.get("name", "")).lower()
        for category in coco.get("categories", [])
    }


def occupied_category_ids(coco: dict[str, Any]) -> set[int]:
    """Infer category ids that represent occupied parking spaces or vehicles."""
    categories = category_name_lookup(coco)
    occupied_ids = {
        category_id
        for category_id, name in categories.items()
        if any(token in name for token in ("occupied", "car", "vehicle"))
    }

    if occupied_ids:
        return occupied_ids

    LOGGER.warning("No occupied-like category names found; using every annotation as occupied.")
    return {int(annotation["category_id"]) for annotation in coco.get("annotations", [])}


def image_path_for(split_dir: Path, file_name: str) -> Path:
    """Resolve an image path from a COCO file_name entry."""
    candidate = split_dir / file_name
    if candidate.exists():
        return candidate

    matches = list(split_dir.rglob(Path(file_name).name))
    if matches:
        return matches[0]

    return candidate


def clamp_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding: int = 0,
) -> tuple[int, int, int, int]:
    """Convert a COCO bbox to a clamped integer xyxy region."""
    x, y, width, height = bbox
    x1 = max(0, int(round(x)) - padding)
    y1 = max(0, int(round(y)) - padding)
    x2 = min(image_width, int(round(x + width)) + padding)
    y2 = min(image_height, int(round(y + height)) + padding)
    return x1, y1, x2, y2


def boxes_intersect(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    """Return True when two xyxy boxes overlap with positive area."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    return right > left and bottom > top


def crop_image(image: Any, region: tuple[int, int, int, int]) -> Any | None:
    """Crop an image to an xyxy region, returning None for invalid regions."""
    x1, y1, x2, y2 = region
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def safe_crop_size(region: tuple[int, int, int, int], image_width: int, image_height: int) -> tuple[int, int]:
    """Return a valid crop width and height for the target image."""
    crop_width = max(1, min(region[2] - region[0], image_width))
    crop_height = max(1, min(region[3] - region[1], image_height))
    return crop_width, crop_height


def sample_empty_region(
    image_width: int,
    image_height: int,
    crop_width: int,
    crop_height: int,
    avoid_boxes: list[tuple[int, int, int, int]],
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    """Sample a random crop that does not overlap occupied boxes."""
    if crop_width > image_width or crop_height > image_height:
        return None

    max_x = image_width - crop_width
    max_y = image_height - crop_height

    for _ in range(MAX_EMPTY_ATTEMPTS):
        x1 = rng.randint(0, max_x) if max_x > 0 else 0
        y1 = rng.randint(0, max_y) if max_y > 0 else 0
        candidate = (x1, y1, x1 + crop_width, y1 + crop_height)
        if not any(boxes_intersect(candidate, box) for box in avoid_boxes):
            return candidate

    return None


def write_crop(output_dir: Path, file_name: str, crop: Any) -> bool:
    """Write an image crop to disk and return whether the write succeeded."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / file_name
    return bool(cv2.imwrite(str(output_path), crop))


def annotations_by_image(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Group COCO annotations by their image id."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)
    return grouped


def prepare_split(raw_dir: Path, split: str, rng: random.Random) -> tuple[int, int]:
    """Prepare occupied and empty crops for one dataset split."""
    split_dir = raw_dir / split
    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {annotation_path}")

    coco = load_coco_json(annotation_path)
    occupied_ids = occupied_category_ids(coco)
    grouped_annotations = annotations_by_image(coco)
    output_split_dir = DATASET_DIR / split
    occupied_output_dir = output_split_dir / "occupied"
    empty_output_dir = output_split_dir / "empty"

    occupied_count = 0
    empty_count = 0

    for image_index, image_info in enumerate(coco.get("images", []), start=1):
        image_id = int(image_info["id"])
        image_path = image_path_for(split_dir, str(image_info["file_name"]))
        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Skipping unreadable image: %s", image_path)
            continue

        image_height, image_width = image.shape[:2]
        occupied_annotations = [
            annotation
            for annotation in grouped_annotations.get(image_id, [])
            if int(annotation.get("category_id", -1)) in occupied_ids
        ]

        occupied_boxes = [
            clamp_bbox(annotation["bbox"], image_width, image_height, padding=BBOX_PADDING)
            for annotation in occupied_annotations
        ]

        for annotation, occupied_box in zip(occupied_annotations, occupied_boxes, strict=False):
            occupied_crop = crop_image(image, occupied_box)
            if occupied_crop is None or occupied_crop.size == 0:
                continue

            base_name = Path(str(image_info["file_name"])).stem
            occupied_name = f"{base_name}_ann{annotation['id']}_occupied.jpg"
            if write_crop(occupied_output_dir, occupied_name, occupied_crop):
                occupied_count += 1

            crop_width, crop_height = safe_crop_size(occupied_box, image_width, image_height)
            empty_region = sample_empty_region(
                image_width=image_width,
                image_height=image_height,
                crop_width=crop_width,
                crop_height=crop_height,
                avoid_boxes=occupied_boxes,
                rng=rng,
            )
            if empty_region is None:
                continue

            empty_crop = crop_image(image, empty_region)
            if empty_crop is None or empty_crop.size == 0:
                continue

            empty_name = f"{base_name}_ann{annotation['id']}_empty.jpg"
            if write_crop(empty_output_dir, empty_name, empty_crop):
                empty_count += 1

        if image_index % 250 == 0:
            LOGGER.info(
                "%s: processed %d images, saved %d occupied and %d empty crops",
                split,
                image_index,
                occupied_count,
                empty_count,
            )

    return empty_count, occupied_count


def reset_output_dataset() -> None:
    """Reset the prepared CNN dataset directory."""
    for split in SPLITS:
        split_dir = DATASET_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for class_name in CLASS_NAMES:
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)


def validate_raw_dir(raw_dir: Path) -> None:
    """Validate that the raw COCO dataset is separate from prepared output data."""
    resolved_raw_dir = raw_dir.resolve()
    resolved_dataset_dir = DATASET_DIR.resolve()
    unsafe_split_dirs = [resolved_dataset_dir / split for split in SPLITS]

    if resolved_raw_dir == resolved_dataset_dir or any(
        resolved_raw_dir == split_dir or resolved_raw_dir.is_relative_to(split_dir)
        for split_dir in unsafe_split_dirs
    ):
        raise ValueError(
            "Raw COCO data must not be data/cnn_dataset itself or one of its prepared "
            "split folders. Use a separate archive folder, for example: "
            "python src/prepare_data.py --data data/cnn_dataset/archive"
        )


def prepare_dataset(raw_dir: Path) -> None:
    """Prepare every configured dataset split from raw COCO annotations."""
    ensure_project_dirs()
    validate_raw_dir(raw_dir)
    reset_output_dataset()
    rng = random.Random(SEED)

    for split in SPLITS:
        LOGGER.info("Preparing %s split from %s", split, raw_dir / split)
        empty_count, occupied_count = prepare_split(raw_dir, split, rng)
        LOGGER.info("%s complete: %d empty, %d occupied", split, empty_count, occupied_count)


def main() -> None:
    """Run dataset preparation from the command line."""
    configure_logging()
    args = parse_args()
    raw_dir = resolve_raw_dir(args.data)
    prepare_dataset(raw_dir)


if __name__ == "__main__":
    main()
