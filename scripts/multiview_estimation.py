"""Estimate total boxes in a regular stack from front and side detections.

This module does not detect invisible objects. It uses visible detections to
infer stack dimensions under the assumption that boxes form a complete grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Sequence

Box = Sequence[float]


@dataclass(frozen=True)
class FaceGrid:
    """Detected grid dimensions on one visible face."""

    columns: int
    rows: int


@dataclass(frozen=True)
class StackEstimate:
    """Inferred cuboid dimensions and resulting physical box total."""

    width: int
    depth: int
    height: int
    total: int
    automatic_width: int
    automatic_depth: int
    automatic_height: int
    note: str | None = None


def _cluster_count(values: list[float], tolerance: float) -> int:
    """Count coordinate clusters while tolerating perspective and label noise."""
    if not values:
        return 0
    clusters: list[list[float]] = []
    for value in sorted(values):
        if not clusters or abs(value - sum(clusters[-1]) / len(clusters[-1])) > tolerance:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    return len(clusters)


def face_grid(boxes: Sequence[Box]) -> FaceGrid:
    """Approximate visible columns and rows from YOLO xyxy detections."""
    if not boxes:
        return FaceGrid(columns=0, rows=0)

    widths = [max(1.0, float(box[2]) - float(box[0])) for box in boxes]
    heights = [max(1.0, float(box[3]) - float(box[1])) for box in boxes]
    x_centers = [(float(box[0]) + float(box[2])) / 2.0 for box in boxes]
    y_centers = [(float(box[1]) + float(box[3])) / 2.0 for box in boxes]
    return FaceGrid(
        columns=_cluster_count(x_centers, max(12.0, median(widths) * 0.45)),
        rows=_cluster_count(y_centers, max(12.0, median(heights) * 0.45)),
    )


def estimate_stack(
    front_boxes: Sequence[Box],
    side_boxes: Sequence[Box],
    width: int | None = None,
    depth: int | None = None,
    height: int | None = None,
) -> StackEstimate:
    """Estimate total physical boxes from perpendicular views of one stack.

    Front-view columns provide stack width, side-view columns provide stack
    depth, and the greater inferred row count provides height. User supplied
    dimensions override the automatic estimates.
    """
    front = face_grid(front_boxes)
    side = face_grid(side_boxes)
    automatic_height = max(front.rows, side.rows)
    selected_width = width or front.columns
    selected_depth = depth or side.columns
    selected_height = height or automatic_height

    if selected_width <= 0 or selected_depth <= 0 or selected_height <= 0:
        raise ValueError("Unable to estimate stack dimensions from the uploaded images.")

    note = None
    if front.rows and side.rows and abs(front.rows - side.rows) > 1:
        note = (
            "Front and side views suggest different layer counts. "
            "Review the estimate and enter dimensions manually if needed."
        )

    return StackEstimate(
        width=selected_width,
        depth=selected_depth,
        height=selected_height,
        total=selected_width * selected_depth * selected_height,
        automatic_width=front.columns,
        automatic_depth=side.columns,
        automatic_height=automatic_height,
        note=note,
    )
