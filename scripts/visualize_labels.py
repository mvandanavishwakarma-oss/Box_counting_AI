"""Render random YOLO-labelled images to visually inspect annotations."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def draw_labels(image_path: Path, label_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    height, width = image.shape[:2]
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_id, x_center, y_center, box_width, box_height = map(float, line.split())
        xmin = int((x_center - box_width / 2) * width)
        ymin = int((y_center - box_height / 2) * height)
        xmax = int((x_center + box_width / 2) * width)
        ymax = int((y_center + box_height / 2) * height)
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"box ({int(class_id)})",
            (xmin, max(20, ymin - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
    return image


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true", help="Display rendered images.")
    parser.add_argument(
        "--output-dir", type=Path, default=root / "outputs" / "predictions" / "previews"
    )
    args = parser.parse_args()

    image_dir = root / "dataset" / "images" / args.split
    label_dir = root / "dataset" / "labels" / args.split
    candidates = [
        image for image in image_dir.iterdir()
        if image.suffix.lower() in IMAGE_EXTENSIONS and (label_dir / f"{image.stem}.txt").exists()
    ]
    if not candidates:
        raise SystemExit(f"No labelled images found in {image_dir}.")

    random.seed(args.seed)
    selected = random.sample(candidates, min(args.samples, len(candidates)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in selected:
        rendered = draw_labels(image_path, label_dir / f"{image_path.stem}.txt")
        output_path = args.output_dir / image_path.name
        cv2.imwrite(str(output_path), rendered)
        print(f"Saved preview: {output_path}")
        if args.show:
            cv2.imshow(image_path.name, rendered)
            cv2.waitKey(0)
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
