"""Command dispatcher for the parking occupancy CNN project."""

from pathlib import Path
import argparse
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    """Parse top-level project commands."""
    parser = argparse.ArgumentParser(description="Parking occupancy CNN workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare CNN crops from COCO JSON.")
    prepare_parser.add_argument("--data", type=str, default=None, help="Raw COCO dataset root.")

    train_parser = subparsers.add_parser("train", help="Train the custom CNN.")
    train_parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")

    subparsers.add_parser("evaluate", help="Evaluate the trained CNN.")
    subparsers.add_parser("grad-cam", help="Generate Grad-CAM results.")

    predict_parser = subparsers.add_parser("predict", help="Predict occupancy in a full image.")
    predict_parser.add_argument("--image", required=True, type=str, help="Path to an input image.")
    predict_parser.add_argument("--window-width", type=int, default=96, help="Sliding-window width.")
    predict_parser.add_argument("--window-height", type=int, default=96, help="Sliding-window height.")
    predict_parser.add_argument("--stride", type=int, default=48, help="Sliding-window stride.")

    return parser.parse_args()


def main() -> None:
    """Run the requested workflow command."""
    args = parse_args()

    if args.command == "prepare":
        from config import resolve_raw_dir
        from prepare_data import configure_logging, prepare_dataset

        configure_logging()
        prepare_dataset(resolve_raw_dir(args.data))
    elif args.command == "train":
        from config import EPOCHS
        from train import configure_logging, train_model

        configure_logging()
        train_model(epochs=args.epochs or EPOCHS)
    elif args.command == "evaluate":
        from evaluate import configure_logging, evaluate_model

        configure_logging()
        evaluate_model()
    elif args.command == "grad-cam":
        from grad_cam import configure_logging, generate_gradcam_results

        configure_logging()
        generate_gradcam_results()
    elif args.command == "predict":
        from predict import configure_logging, predict_image

        configure_logging()
        predict_image(
            image_path=Path(args.image).expanduser().resolve(),
            window_width=args.window_width,
            window_height=args.window_height,
            stride=args.stride,
        )


if __name__ == "__main__":
    main()
