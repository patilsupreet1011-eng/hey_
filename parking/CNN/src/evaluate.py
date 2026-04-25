"""Evaluate the trained parking occupancy CNN on the test split."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import logging
from typing import Any

from bootstrap import ensure_project_venv

ensure_project_venv()

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import BATCH_SIZE, DATASET_DIR, IMG_SIZE, MODEL_PATH


LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for this script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def make_test_generator() -> Any:
    """Create the deterministic test image generator."""
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255.0)
    return test_datagen.flow_from_directory(
        DATASET_DIR / "test",
        target_size=IMG_SIZE,
        color_mode="rgb",
        classes=["empty", "occupied"],
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )


def evaluate_model() -> None:
    """Load the trained model and report confusion matrix and classification metrics."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    test_generator = make_test_generator()
    probabilities = model.predict(test_generator, verbose=1).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    labels = test_generator.classes.astype(int)

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(
        labels,
        predictions,
        target_names=["empty", "occupied"],
        labels=[0, 1],
        zero_division=0,
    )

    LOGGER.info("Confusion matrix [rows=true, cols=pred]:\n%s", np.array2string(matrix))
    LOGGER.info("Classification report:\n%s", report)


def main() -> None:
    """Run evaluation from the command line."""
    configure_logging()
    evaluate_model()


if __name__ == "__main__":
    main()
