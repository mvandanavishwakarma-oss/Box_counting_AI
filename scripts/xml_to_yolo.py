"""Convert Pascal VOC box annotations to YOLOv8 text labels."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_NAME = "box"
CLASS_ID = 0


def warning(message: str) -> None:
    print(f"WARNING: {message}")


def convert_xml(xml_path: Path, label_path: Path) -> tuple[int, bool]:
    """Convert one XML file; return the number of valid boxes and parse status."""
    try:
        root = ET.parse(xml_path).getroot()
        width = float(root.findtext("size/width", "0"))
        height = float(root.findtext("size/height", "0"))
        if width <= 0 or height <= 0:
            raise ValueError("invalid image dimensions")
    except (ET.ParseError, OSError, ValueError) as exc:
        warning(f"Corrupted annotation {xml_path.name}: {exc}")
        label_path.write_text("", encoding="utf-8")
        return 0, False

    labels: list[str] = []
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() != CLASS_NAME:
            warning(f"Skipping non-{CLASS_NAME} object in {xml_path.name}")
            continue
        try:
            box = obj.find("bndbox")
            if box is None:
                raise ValueError("missing bndbox")
            xmin = max(0.0, min(width, float(box.findtext("xmin", ""))))
            ymin = max(0.0, min(height, float(box.findtext("ymin", ""))))
            xmax = max(0.0, min(width, float(box.findtext("xmax", ""))))
            ymax = max(0.0, min(height, float(box.findtext("ymax", ""))))
            if xmax <= xmin or ymax <= ymin:
                raise ValueError("invalid bounding-box coordinates")
        except ValueError as exc:
            warning(f"Skipping corrupted box in {xml_path.name}: {exc}")
            continue

        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        labels.append(
            f"{CLASS_ID} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
    return len(labels), True


def convert_split(dataset_dir: Path, split: str) -> dict[str, int]:
    image_dir = dataset_dir / "images" / split
    xml_dir = dataset_dir / "annotations_xml" / split
    label_dir = dataset_dir / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    xml_by_stem = {path.stem.lower(): path for path in xml_dir.glob("*.xml")}
    used_xml: set[Path] = set()
    stats = {"images": len(images), "labels": 0, "boxes": 0, "corrupted": 0}

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        xml_path = xml_by_stem.get(image_path.stem.lower())
        if xml_path is None:
            warning(f"Missing XML annotation for {split} image {image_path.name}")
            label_path.write_text("", encoding="utf-8")
            stats["labels"] += 1
            stats["corrupted"] += 1
            continue

        used_xml.add(xml_path)
        boxes, valid = convert_xml(xml_path, label_path)
        stats["labels"] += 1
        stats["boxes"] += boxes
        if not valid:
            stats["corrupted"] += 1

    for xml_path in sorted(set(xml_by_stem.values()) - used_xml):
        warning(f"Missing image for {split} XML annotation {xml_path.name}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset",
        help="Dataset root containing images, labels, and annotations_xml.",
    )
    args = parser.parse_args()

    total = {"images": 0, "labels": 0, "boxes": 0, "corrupted": 0}
    for split in ("train", "val"):
        stats = convert_split(args.dataset, split)
        for key in total:
            total[key] += stats[key]
        print(
            f"{split}: {stats['images']} images, {stats['labels']} labels, "
            f"{stats['boxes']} boxes, {stats['corrupted']} corrupted annotations"
        )

    print(
        f"total: {total['images']} images, {total['labels']} labels, "
        f"{total['boxes']} boxes, {total['corrupted']} corrupted annotations"
    )


if __name__ == "__main__":
    main()
