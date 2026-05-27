"""Detect boxes and print the object count for each processed frame or image."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    default_weights = (
        root / "outputs" / "trained_weights" / "yolov8n_box_detector" / "weights" / "best.pt"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=default_weights,
        help=f"Model weights path. Default: {default_weights}",
    )
    parser.add_argument("--source", default=str(root / "dataset" / "images" / "val"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(
            f"Weights file not found: {args.weights}\n"
            "Train the model first or provide --weights path/to/best.pt."
        )

    model = YOLO(str(args.weights))
    results = model.predict(
        source=args.source,
        conf=args.confidence,
        save=args.save,
        project=str(root / "outputs" / "predictions"),
        name="counts",
        stream=True,
    )
    for result in results:
        count = len(result.boxes)
        print(f"{Path(result.path).name}: {count} box(es)")


if __name__ == "__main__":
    main()
