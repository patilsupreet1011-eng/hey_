"""Run sliding-window parking occupancy prediction on a full image."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import argparse
import logging
from dataclasses import dataclass

from bootstrap import ensure_project_venv

ensure_project_venv()

import cv2
import numpy as np
import tensorflow as tf

from config import BATCH_SIZE, IMG_SIZE, MODEL_PATH


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowPrediction:
    """Prediction metadata for one sliding-window crop."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: int
    confidence: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for image prediction."""
    parser = argparse.ArgumentParser(description="Predict parking occupancy on a full image.")
    parser.add_argument("--image", required=True, type=str, help="Path to an input image.")
    parser.add_argument("--window-width", type=int, default=96, help="Sliding-window width.")
    parser.add_argument("--window-height", type=int, default=96, help="Sliding-window height.")
    parser.add_argument("--stride", type=int, default=48, help="Sliding-window stride.")
    return parser.parse_args()


def configure_logging() -> None:
    """Configure console logging for this script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def positions_for_axis(length: int, window: int, stride: int) -> list[int]:
    """Return sliding-window start positions that include the image edge."""
    if stride <= 0:
        raise ValueError("Stride must be a positive integer.")

    if window >= length:
        return [0]

    positions = list(range(0, length - window + 1, stride))
    last_position = length - window
    if positions[-1] != last_position:
        positions.append(last_position)
    return positions


def sliding_windows(
    image_shape: tuple[int, int, int],
    window_width: int,
    window_height: int,
    stride: int,
) -> list[tuple[int, int, int, int]]:
    """Generate xyxy sliding-window regions for an image shape."""
    image_height, image_width = image_shape[:2]
    window_width = min(window_width, image_width)
    window_height = min(window_height, image_height)
    x_positions = positions_for_axis(image_width, window_width, stride)
    y_positions = positions_for_axis(image_height, window_height, stride)

    return [
        (x, y, x + window_width, y + window_height)
        for y in y_positions
        for x in x_positions
    ]


def preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Resize and normalize a BGR crop for CNN inference."""
    resized = cv2.resize(crop_bgr, IMG_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype("float32") / 255.0


def predict_windows(
    model: tf.keras.Model,
    image_bgr: np.ndarray,
    windows: list[tuple[int, int, int, int]],
) -> list[WindowPrediction]:
    """Predict binary occupancy for every sliding-window crop."""
    predictions: list[WindowPrediction] = []

    for start in range(0, len(windows), BATCH_SIZE):
        batch_windows = windows[start : start + BATCH_SIZE]
        batch = np.stack(
            [preprocess_crop(image_bgr[y1:y2, x1:x2]) for x1, y1, x2, y2 in batch_windows],
            axis=0,
        )
        probabilities = model.predict(batch, verbose=0).ravel()

        for region, occupied_probability in zip(batch_windows, probabilities, strict=False):
            label = int(occupied_probability >= 0.5)
            confidence = float(occupied_probability if label == 1 else 1.0 - occupied_probability)
            predictions.append(WindowPrediction(*region, label=label, confidence=confidence))

    return predictions


def draw_predictions(image_bgr: np.ndarray, predictions: list[WindowPrediction]) -> np.ndarray:
    """Draw class-colored rectangles and confidences on a copy of the image."""
    annotated = image_bgr.copy()
    for prediction in predictions:
        color = (0, 0, 255) if prediction.label == 1 else (0, 180, 0)
        class_name = "occupied" if prediction.label == 1 else "empty"
        label_text = f"{class_name} {prediction.confidence:.2f}"
        cv2.rectangle(
            annotated,
            (prediction.x1, prediction.y1),
            (prediction.x2, prediction.y2),
            color,
            2,
        )
        cv2.putText(
            annotated,
            label_text,
            (prediction.x1 + 4, max(14, prediction.y1 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def summarize_predictions(predictions: list[WindowPrediction]) -> str:
    """Build the required text summary for sliding-window predictions."""
    total = len(predictions)
    occupied = sum(1 for prediction in predictions if prediction.label == 1)
    empty = total - occupied
    occupancy = (occupied / total * 100.0) if total else 0.0
    return (
        f"total slots detected: {total}\n"
        f"empty count: {empty}\n"
        f"occupied count: {occupied}\n"
        f"occupancy %: {occupancy:.2f}"
    )


def predict_image(image_path: Path, window_width: int, window_height: int, stride: int) -> Path:
    """Run sliding-window prediction on a full image and save an annotated result."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")

    model = tf.keras.models.load_model(MODEL_PATH)
    windows = sliding_windows(image_bgr.shape, window_width, window_height, stride)
    predictions = predict_windows(model, image_bgr, windows)
    annotated = draw_predictions(image_bgr, predictions)

    output_path = image_path.with_name(f"{image_path.stem}_result.jpg")
    cv2.imwrite(str(output_path), annotated)

    print(summarize_predictions(predictions))
    LOGGER.info("Saved annotated prediction image to %s", output_path)
    return output_path


def main() -> None:
    """Run full-image prediction from the command line."""
    configure_logging()
    args = parse_args()
    predict_image(
        image_path=Path(args.image).expanduser().resolve(),
        window_width=args.window_width,
        window_height=args.window_height,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
