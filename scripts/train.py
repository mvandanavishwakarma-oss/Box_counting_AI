"""Train a YOLOv8 nano box detector."""

from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(root / "dataset" / "data.yaml"),
        epochs=50,
        imgsz=640,
        project=str(root / "outputs" / "trained_weights"),
        name="yolov8n_box_detector",
    )


if __name__ == "__main__":
    main()
