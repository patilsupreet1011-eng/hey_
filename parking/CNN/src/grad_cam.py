"""Generate Grad-CAM visualizations for the parking occupancy CNN."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import logging

from bootstrap import ensure_project_venv

ensure_project_venv()

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import DATASET_DIR, IMG_SIZE, MODEL_PATH, PROJECT_ROOT


LOGGER = logging.getLogger(__name__)
OUTPUT_PATH = PROJECT_ROOT / "gradcam_results.png"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def configure_logging() -> None:
    """Configure console logging for this script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def find_last_conv2d_layer(model: tf.keras.Model) -> tf.keras.layers.Conv2D:
    """Return the last Conv2D layer in a Keras model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise ValueError("No Conv2D layer found in model.")


def load_and_preprocess_image(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an image and return original BGR plus model-ready RGB batch."""
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"Unable to read image: {image_path}")

    resized = cv2.resize(original, IMG_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    return original, np.expand_dims(rgb, axis=0)


def make_gradcam_heatmap(
    model: tf.keras.Model,
    image_batch: np.ndarray,
    conv_layer: tf.keras.layers.Conv2D,
    target_class: int,
) -> np.ndarray:
    """Create a normalized Grad-CAM heatmap for an input image batch."""
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        if target_class == 1:
            class_score = predictions[:, 0]
        else:
            class_score = 1.0 - predictions[:, 0]

    gradients = tape.gradient(class_score, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap_max = tf.reduce_max(heatmap)

    if float(heatmap_max) == 0.0:
        return np.zeros(heatmap.shape, dtype="float32")

    return (heatmap / heatmap_max).numpy()


def overlay_heatmap(original_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on the original BGR image."""
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap_uint8, (original_bgr.shape[1], original_bgr.shape[0]))
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_bgr, 1.0 - alpha, heatmap_color, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def sample_test_images() -> list[tuple[Path, int]]:
    """Collect two empty and two occupied samples from the prepared test split."""
    samples: list[tuple[Path, int]] = []
    for class_name, target_class in (("empty", 0), ("occupied", 1)):
        class_dir = DATASET_DIR / "test" / class_name
        image_paths = sorted(
            path for path in class_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )[:2]
        if len(image_paths) < 2:
            LOGGER.warning("Found only %d %s test samples.", len(image_paths), class_name)
        samples.extend((path, target_class) for path in image_paths)
    return samples


def save_gradcam_grid(overlays: list[tuple[np.ndarray, str]], output_path: Path) -> None:
    """Save Grad-CAM overlays as a compact grid image."""
    if not overlays:
        raise ValueError("No Grad-CAM overlays to save.")

    columns = min(2, len(overlays))
    rows = int(np.ceil(len(overlays) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows))
    axes_array = np.array(axes).reshape(-1)

    for axis in axes_array:
        axis.axis("off")

    for axis, (overlay, title) in zip(axes_array, overlays, strict=False):
        axis.imshow(overlay)
        axis.set_title(title)

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def generate_gradcam_results() -> None:
    """Generate Grad-CAM overlays for empty and occupied test samples."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    conv_layer = find_last_conv2d_layer(model)
    LOGGER.info("Using last Conv2D layer: %s", conv_layer.name)

    overlays: list[tuple[np.ndarray, str]] = []
    for image_path, target_class in sample_test_images():
        original, image_batch = load_and_preprocess_image(image_path)
        heatmap = make_gradcam_heatmap(model, image_batch, conv_layer, target_class)
        overlay = overlay_heatmap(original, heatmap)
        title = f"{image_path.parent.name}: {image_path.name[:28]}"
        overlays.append((overlay, title))

    save_gradcam_grid(overlays, OUTPUT_PATH)
    LOGGER.info("Saved Grad-CAM results to %s", OUTPUT_PATH)


def main() -> None:
    """Run Grad-CAM generation from the command line."""
    configure_logging()
    generate_gradcam_results()


if __name__ == "__main__":
    main()
