"""Validate YOLO labels and their matching Pascal VOC source annotations."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def inspect_xml(xml_path: Path) -> str | None:
    try:
        root = ET.parse(xml_path).getroot()
        width = float(root.findtext("size/width", "0"))
        height = float(root.findtext("size/height", "0"))
        if width <= 0 or height <= 0:
            return "invalid image dimensions"
        for obj in root.findall("object"):
            box = obj.find("bndbox")
            if box is None:
                return "object has no bndbox"
            xmin = float(box.findtext("xmin", ""))
            ymin = float(box.findtext("ymin", ""))
            xmax = float(box.findtext("xmax", ""))
            ymax = float(box.findtext("ymax", ""))
            if xmax <= xmin or ymax <= ymin:
                return "invalid bounding-box coordinates"
    except (ET.ParseError, OSError, ValueError) as exc:
        return str(exc)
    return None


def inspect_label(label_path: Path) -> str | None:
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return "empty label file"
    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except (IndexError, ValueError):
            return f"invalid label values at line {line_number}"
        if len(fields) != 5 or class_id != 0:
            return f"invalid class or column count at line {line_number}"
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            return f"non-normalized coordinates at line {line_number}"
        if coordinates[2] <= 0 or coordinates[3] <= 0:
            return f"non-positive box size at line {line_number}"
    return None


def verify_split(dataset_dir: Path, split: str) -> tuple[dict[str, int], list[str]]:
    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split
    xml_dir = dataset_dir / "annotations_xml" / split

    images = {
        path.stem: path
        for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    }
    labels = {path.stem: path for path in label_dir.glob("*.txt")}
    xml_files = {path.stem: path for path in xml_dir.glob("*.xml")}
    warnings: list[str] = []

    for stem, image_path in sorted(images.items()):
        if stem not in labels:
            warnings.append(f"{split}: missing label for image {image_path.name}")
        if stem not in xml_files:
            warnings.append(f"{split}: missing XML for image {image_path.name}")
    for stem, label_path in sorted(labels.items()):
        if stem not in images:
            warnings.append(f"{split}: missing image for label {label_path.name}")
        issue = inspect_label(label_path)
        if issue:
            warnings.append(f"{split}: {label_path.name}: {issue}")
    for stem, xml_path in sorted(xml_files.items()):
        if stem not in images:
            warnings.append(f"{split}: missing image for XML {xml_path.name}")
        issue = inspect_xml(xml_path)
        if issue:
            warnings.append(f"{split}: corrupted annotation {xml_path.name}: {issue}")

    stats = {
        "images": len(images),
        "labels": len(labels),
        "xml": len(xml_files),
        "warnings": len(warnings),
    }
    return stats, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset",
    )
    args = parser.parse_args()

    total = {"images": 0, "labels": 0, "xml": 0, "warnings": 0}
    all_warnings: list[str] = []
    for split in ("train", "val"):
        stats, warnings = verify_split(args.dataset, split)
        for key in total:
            total[key] += stats[key]
        all_warnings.extend(warnings)
        print(
            f"{split}: {stats['images']} images, {stats['labels']} labels, "
            f"{stats['xml']} XML annotations"
        )

    if all_warnings:
        print("\nWARNINGS:")
        for message in all_warnings:
            print(f"WARNING: {message}")
    else:
        print("\nNo dataset integrity warnings found.")

    print(
        f"\ntotal: {total['images']} images, {total['labels']} labels, "
        f"{total['xml']} XML annotations, {total['warnings']} warnings"
    )


if __name__ == "__main__":
    main()
