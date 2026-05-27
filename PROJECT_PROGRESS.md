# Box Counting Project: Work Completed

## Project Overview

This project prepares a computer vision pipeline for detecting and counting boxes using Ultralytics YOLOv8. The source dataset contains images and Pascal VOC XML annotations, which have been organized and converted into YOLO-compatible labels.

## Completed Work

### 1. Project Structure Created

The project has been organized into a professional training and inference layout:

```text
box_counting_project/
|-- dataset/
|   |-- images/
|   |   |-- train/
|   |   `-- val/
|   |-- labels/
|   |   |-- train/
|   |   `-- val/
|   |-- annotations_xml/
|   |   |-- train/
|   |   `-- val/
|   |-- samples/
|   `-- data.yaml
|-- scripts/
|-- models/
|-- outputs/
|   |-- predictions/
|   |-- logs/
|   `-- trained_weights/
|-- notebooks/
|-- configs/
|-- tests/
|-- requirements.txt
|-- README.md
`-- .gitignore
```

### 2. Dataset Organized

The original data source was preserved. Image and XML annotation files were copied into the YOLOv8 dataset layout with their original filenames unchanged.

| Split | Images | Pascal VOC XML Files |
| --- | ---: | ---: |
| Train | 48 | 48 |
| Validation | 5 | 5 |
| Total | 53 | 53 |

### 3. Pascal VOC XML Converted to YOLO Labels

The script `scripts/xml_to_yolo.py` converts XML bounding boxes to normalized YOLO format:

```text
class_id x_center y_center width height
```

Configuration:

- Class name: `box`
- Class ID: `0`
- Bounding box coordinates are normalized to image width and height.
- A matching `.txt` label file is generated for every image.

Conversion results:

| Split | YOLO Label Files | Annotated Boxes |
| --- | ---: | ---: |
| Train | 48 | 669 |
| Validation | 5 | 61 |
| Total | 53 | 730 |

Sample label content from `dataset/labels/train/1.1.txt`:

```text
0 0.201268 0.205405 0.397781 0.405405
0 0.543582 0.213514 0.370840 0.412613
0 0.837956 0.196396 0.322504 0.376577
```

### 4. YOLO Dataset Configuration Added

The file `dataset/data.yaml` is configured for YOLOv8:

```yaml
path: dataset
train: images/train
val: images/val

names:
  0: box
```

### 5. Dataset Verification Implemented

The script `scripts/verify_dataset.py` checks:

- Missing YOLO labels
- Missing source images
- Missing XML annotations
- Corrupted Pascal VOC annotations
- Empty or invalid YOLO label files
- Coordinates outside normalized YOLO bounds

Latest verification result:

```text
train: 48 images, 48 labels, 48 XML annotations
val: 5 images, 5 labels, 5 XML annotations

No dataset integrity warnings found.

total: 53 images, 53 labels, 53 XML annotations, 0 warnings
```

### 6. Annotation Visualization Script Implemented

The script `scripts/visualize_labels.py`:

- Randomly selects labelled images.
- Draws YOLO bounding boxes and class labels.
- Saves rendered previews under `outputs/predictions/previews/`.
- Optionally displays previews interactively with `--show`.

Example:

```bash
python scripts/visualize_labels.py --split val --samples 5
```

### 7. Training and Inference Scripts Implemented

| Script | Purpose |
| --- | --- |
| `scripts/train.py` | Trains a YOLOv8 nano detector using `yolov8n.pt`, `epochs=50`, and `imgsz=640`. |
| `scripts/predict.py` | Runs model predictions on images, folders, or video sources. |
| `scripts/count_boxes.py` | Detects objects and prints the box count for each image or frame. |
| `scripts/multiview_estimation.py` | Reserved placeholder for later multi-view counting logic. |

### 8. Dependencies and Ignore Rules Added

`requirements.txt` contains the main computer vision and deep learning dependencies:

```text
ultralytics
opencv-python
numpy
matplotlib
lxml
torch
torchvision
pyyaml
```

`.gitignore` excludes Python caches, environment folders, generated model artifacts, prediction outputs, and local dataset contents.

## Useful Commands

Install required packages:

```bash
pip install -r requirements.txt
```

Regenerate YOLO labels from XML:

```bash
python scripts/xml_to_yolo.py
```

Verify dataset integrity:

```bash
python scripts/verify_dataset.py
```

Generate annotation previews:

```bash
python scripts/visualize_labels.py --split val --samples 5
```

Train the YOLOv8 model:

```bash
python scripts/train.py
```

Run predictions with trained weights:

```bash
python scripts/predict.py --weights path/to/best.pt
```

Count detected boxes:

```bash
python scripts/count_boxes.py --weights path/to/best.pt
```

## Web UI

`app.py` provides a lightweight Flask interface for testing the trained model and estimating hidden inventory in a regular box stack:

- Upload front and side images of the same stack from the browser.
- Run YOLOv8 detection with an adjustable confidence threshold.
- Display both annotated images and their detected-box counts.
- Keep visible detections separate from the estimated physical total.
- Infer hidden boxes under a complete rectangular-stack assumption using `front width x side depth x height`.
- Accept manually entered stack dimensions when automatic grid inference needs correction.

Run the local server:

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in a browser.

## Current Status

The dataset is organized, converted, and verified for YOLOv8 training. Training has been completed and the trained `best.pt` weights are available under `outputs/trained_weights/yolov8n_box_detector/weights/`. The local web UI is available for two-view visible detection and regular-stack total estimation, including boxes hidden from camera views.
