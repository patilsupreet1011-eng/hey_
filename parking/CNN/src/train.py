"""Train a custom CNN for binary parking slot occupancy detection."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import argparse
import logging
from typing import Any

from bootstrap import ensure_project_venv

ensure_project_venv()

import tensorflow as tf

from config import BATCH_SIZE, DATASET_DIR, EPOCHS, IMG_SIZE, MODEL_PATH, SEED, ensure_project_dirs


LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(description="Train the parking occupancy custom CNN.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Raw COCO dataset root to prepare first when prepared crops are missing.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Configure console logging for this script."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def count_images(directory: Path) -> int:
    """Count supported image files below a directory."""
    if not directory.exists():
        return 0
    return sum(1 for path in directory.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def validate_prepared_dataset() -> None:
    """Fail early when prepared train/valid image folders are missing or empty."""
    missing_or_empty: list[str] = []
    for split in ("train", "valid"):
        for class_name in ("empty", "occupied"):
            class_dir = DATASET_DIR / split / class_name
            if count_images(class_dir) == 0:
                missing_or_empty.append(str(class_dir))

    if missing_or_empty:
        details = "\n".join(f"  - {path}" for path in missing_or_empty)
        raise RuntimeError(
            "Prepared CNN dataset is missing images. Run data preparation before training:\n"
            "  bash run.sh prepare --data /path/to/archive\n\n"
            "Or let training prepare it first:\n"
            "  bash run.sh train --data /path/to/archive\n\n"
            "Empty or missing folders:\n"
            f"{details}"
        )


def prepare_dataset_if_requested(raw_data: str | None) -> None:
    """Prepare the crop dataset when training receives a raw COCO data path."""
    try:
        validate_prepared_dataset()
        return
    except RuntimeError:
        if raw_data is None:
            raise

    from config import resolve_raw_dir
    from prepare_data import prepare_dataset

    LOGGER.info("Prepared crop dataset is missing; preparing from %s", raw_data)
    prepare_dataset(resolve_raw_dir(raw_data))
    validate_prepared_dataset()


def conv_bn_relu(inputs: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    """Apply Conv2D, BatchNormalization, and ReLU as one named unit."""
    x = tf.keras.layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return tf.keras.layers.ReLU(name=f"{name}_relu")(x)


def build_custom_cnn() -> tf.keras.Model:
    """Build the custom Conv2D-only CNN specified for parking occupancy."""
    inputs = tf.keras.layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="parking_slot_input")

    x = conv_bn_relu(inputs, 32, "block1_conv1")
    x = conv_bn_relu(x, 32, "block1_conv2")
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="block1_pool")(x)
    x = tf.keras.layers.Dropout(0.25, name="block1_dropout")(x)

    x = conv_bn_relu(x, 64, "block2_conv1")
    x = conv_bn_relu(x, 64, "block2_conv2")
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="block2_pool")(x)
    x = tf.keras.layers.Dropout(0.25, name="block2_dropout")(x)

    x = conv_bn_relu(x, 128, "block3_conv1")
    x = conv_bn_relu(x, 128, "block3_conv2")
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="block3_pool")(x)
    x = tf.keras.layers.Dropout(0.25, name="block3_dropout")(x)

    x = conv_bn_relu(x, 256, "block4_conv1")
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)

    x = tf.keras.layers.Dense(256, use_bias=False, kernel_initializer="he_normal", name="dense_256")(x)
    x = tf.keras.layers.BatchNormalization(name="dense_256_bn")(x)
    x = tf.keras.layers.ReLU(name="dense_256_relu")(x)
    x = tf.keras.layers.Dropout(0.5, name="dense_256_dropout")(x)

    x = tf.keras.layers.Dense(64, kernel_initializer="he_normal", name="dense_64")(x)
    x = tf.keras.layers.ReLU(name="dense_64_relu")(x)
    x = tf.keras.layers.Dropout(0.3, name="dense_64_dropout")(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="occupancy_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="parking_custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_train_generator() -> Any:
    """Create the augmented training image generator."""
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.6, 1.4],
        shear_range=0.1,
        fill_mode="nearest",
    )
    return train_datagen.flow_from_directory(
        DATASET_DIR / "train",
        target_size=IMG_SIZE,
        color_mode="rgb",
        classes=["empty", "occupied"],
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )


def make_valid_generator() -> Any:
    """Create the validation image generator."""
    valid_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255.0)
    return valid_datagen.flow_from_directory(
        DATASET_DIR / "valid",
        target_size=IMG_SIZE,
        color_mode="rgb",
        classes=["empty", "occupied"],
        class_mode="binary",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )


def make_callbacks() -> list[tf.keras.callbacks.Callback]:
    """Create training callbacks for early stopping, LR reduction, and checkpointing."""
    ensure_project_dirs()
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]


def train_model(epochs: int = EPOCHS, raw_data: str | None = None) -> tf.keras.Model:
    """Train and save the custom CNN model."""
    tf.keras.utils.set_random_seed(SEED)
    ensure_project_dirs()
    prepare_dataset_if_requested(raw_data)

    train_generator = make_train_generator()
    valid_generator = make_valid_generator()
    LOGGER.info("Class mapping: %s", train_generator.class_indices)

    model = build_custom_cnn()
    model.summary(print_fn=LOGGER.info)
    model.fit(
        train_generator,
        validation_data=valid_generator,
        epochs=epochs,
        callbacks=make_callbacks(),
    )
    model.save(MODEL_PATH)
    LOGGER.info("Saved model to %s", MODEL_PATH)
    return model


def main() -> None:
    """Run model training from the command line."""
    configure_logging()
    args = parse_args()
    try:
        train_model(epochs=args.epochs, raw_data=args.data)
    except (RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
