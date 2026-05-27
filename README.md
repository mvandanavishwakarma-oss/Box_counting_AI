# Box Counting Project

A computer vision project for detecting and counting boxes in images and video using YOLOv8. This repository provides an organized starting point for dataset preparation, annotation conversion, model training, prediction, counting, and multi-view estimation.

For a complete Hindi/Hinglish explanation from setup through web UI testing, see `COMPLETE_WORKFLOW_GUIDE_HINDI.md`.

## Structure

- `dataset/`: Images, YOLO labels, source XML annotations, samples, and dataset configuration.
- `scripts/`: Project scripts for preprocessing, training, inference, and counting.
- `models/`: Model assets or locally managed checkpoints.
- `outputs/`: Predictions, logs, and trained model weights.
- `notebooks/`: Exploratory analysis and experiments.
- `configs/`: Additional project configuration files.
- `tests/`: Automated tests.

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Place training and validation images and YOLO-format label files in the corresponding `dataset/images/` and `dataset/labels/` directories. Use `dataset/data.yaml` when training a YOLOv8 model.

## Web UI

After training has produced `outputs/trained_weights/yolov8n_box_detector/weights/best.pt`, start the local two-image box counter:

```bash
python app.py
```

Open `http://127.0.0.1:5000`, upload front and side images of the same regular stack, and click **Estimate Total Boxes**. The result page distinguishes visible YOLO detections from an estimated physical total that includes hidden boxes using:

```text
front width x side depth x stack height
```

Automatic grid inference is a convenience estimate. For irregular stacks or imperfect detection, enter the known stack dimensions in the UI for a reliable total.
