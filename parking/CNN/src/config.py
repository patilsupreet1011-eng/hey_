"""Central configuration for the parking occupancy CNN project."""

from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).parent))


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "cnn_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "parking_cnn.keras"

IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

SPLITS = ("train", "valid", "test")
CLASS_NAMES = ("empty", "occupied")


def resolve_raw_dir(cli_data: str | None = None) -> Path:
    """Resolve the raw COCO dataset directory from CLI input or PARKING_DATA."""
    data_value = cli_data or os.getenv("PARKING_DATA")
    if not data_value:
        raise ValueError("Provide the dataset path with --data or PARKING_DATA.")

    raw_dir = Path(data_value).expanduser()
    return raw_dir.resolve()


def ensure_project_dirs() -> None:
    """Create project output directories used by the training pipeline."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
