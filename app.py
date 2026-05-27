"""Local web UI for counting boxes in two uploaded images."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from flask import Flask, render_template_string, request
from PIL import Image
from ultralytics import YOLO

from scripts.multiview_estimation import estimate_stack

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "outputs" / "trained_weights" / "yolov8n_box_detector" / "weights" / "best.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
model: YOLO | None = None

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Box Counter | YOLOv8</title>
  <style>
    :root { --primary: #0f766e; --surface: #ffffff; --bg: #f1f5f9; --text: #0f172a; }
    * { box-sizing: border-box; }
    body { background: var(--bg); color: var(--text); font-family: Arial, sans-serif; margin: 0; }
    .container { margin: 0 auto; max-width: 1100px; padding: 36px 20px; }
    .card { background: var(--surface); border-radius: 14px; box-shadow: 0 3px 16px #0f172a12; padding: 28px; }
    h1 { color: var(--primary); margin: 0 0 8px; }
    .subtitle { color: #475569; margin: 0 0 26px; }
    form { display: grid; gap: 20px; }
    .uploads, .results, .metrics, .dimensions { display: grid; gap: 18px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    label { color: #334155; display: block; font-weight: bold; margin-bottom: 8px; }
    input[type=file] { border: 1px dashed #94a3b8; border-radius: 8px; padding: 14px; width: 100%; }
    input[type=number] { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; width: 100%; }
    input[type=range] { accent-color: var(--primary); width: 250px; }
    button { background: var(--primary); border: 0; border-radius: 8px; color: white; cursor: pointer;
             font-size: 16px; font-weight: bold; padding: 13px 22px; width: fit-content; }
    .total { background: #ccfbf1; border-radius: 10px; color: #115e59; font-size: 26px;
             font-weight: bold; margin: 26px 0 20px; padding: 18px; text-align: center; }
    .metric { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 15px; text-align: center; }
    .metric strong { color: var(--primary); display: block; font-size: 28px; }
    .dimension-help { color: #64748b; font-size: 13px; margin: 0; }
    .warning { background: #fef3c7; border-radius: 8px; color: #92400e; margin: 14px 0; padding: 12px; }
    .result { border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; }
    .result img { display: block; height: auto; width: 100%; }
    .result p { font-weight: bold; margin: 0; padding: 12px; }
    .error { background: #fee2e2; border-radius: 8px; color: #991b1b; margin-bottom: 18px; padding: 12px; }
    .note { color: #64748b; font-size: 13px; margin-top: 22px; }
    @media (max-width: 720px) { .uploads, .results, .metrics, .dimensions { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main class="container">
    <section class="card">
      <h1>Box Counting Using YOLOv8</h1>
      <p class="subtitle">Upload front and side views of one regular box stack to estimate boxes hidden from view.</p>
      {% if error %}<div class="error">{{ error }}</div>{% endif %}
      <form action="/" method="post" enctype="multipart/form-data">
        <div class="uploads">
          <div><label for="image1">Front View Image</label><input id="image1" name="image1" type="file" accept="image/*" required></div>
          <div><label for="image2">Side View Image</label><input id="image2" name="image2" type="file" accept="image/*" required></div>
        </div>
        <div>
          <label for="confidence">Confidence threshold: <span id="conf-value">{{ confidence }}</span></label>
          <input id="confidence" name="confidence" type="range" min="0.05" max="0.95" step="0.05"
                 value="{{ confidence }}" oninput="document.getElementById('conf-value').textContent=this.value">
        </div>
        <div>
          <label>Optional Stack Dimensions</label>
          <p class="dimension-help">Leave blank for automatic estimation, or enter known grid dimensions for a more reliable hidden-box total.</p>
          <div class="dimensions">
            <input name="width" type="number" min="1" placeholder="Front width (columns)" value="{{ form_dimensions.width }}">
            <input name="depth" type="number" min="1" placeholder="Depth (side columns)" value="{{ form_dimensions.depth }}">
            <input name="height" type="number" min="1" placeholder="Height (layers)" value="{{ form_dimensions.height }}">
          </div>
        </div>
        <button type="submit">Estimate Total Boxes</button>
      </form>
      {% if results %}
        <div class="total">Estimated physical boxes including hidden: {{ estimate.total }}</div>
        <div class="metrics">
          <div class="metric"><strong>{{ visible_detection_count }}</strong>Visible detections across both images</div>
          <div class="metric"><strong>{{ estimate.width }} x {{ estimate.depth }} x {{ estimate.height }}</strong>Width x depth x height</div>
        </div>
        {% if estimate.note %}<div class="warning">{{ estimate.note }}</div>{% endif %}
        <p class="note">Automatic grid estimate: {{ estimate.automatic_width }} x {{ estimate.automatic_depth }} x {{ estimate.automatic_height }}. Manual dimensions, when provided, are used for the reported total.</p>
        <div class="results">
          {% for result in results %}
            <div class="result">
              <img src="data:image/jpeg;base64,{{ result.image }}" alt="Detected boxes in {{ result.name }}">
              <p>{{ result.name }}: {{ result.count }} box(es)</p>
            </div>
          {% endfor %}
        </div>
      {% endif %}
      <p class="note">YOLO detects only visible surfaces. Hidden boxes are estimated only under the assumption of a complete rectangular stack viewed from the front and side; irregular or partly missing stacks require manual correction or additional data.</p>
    </section>
  </main>
</body>
</html>"""


def get_model() -> YOLO:
    global model
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")
    if model is None:
        model = YOLO(str(WEIGHTS))
    return model


def encoded_plot(result) -> str:
    rendered = Image.fromarray(result.plot()[..., ::-1])
    buffer = io.BytesIO()
    rendered.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def predict_upload(upload, confidence: float) -> dict[str, object]:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image file: {upload.filename}")
    try:
        image = Image.open(upload.stream).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not read image: {upload.filename}") from exc

    result = get_model().predict(source=image, conf=confidence, verbose=False)[0]
    return {
        "name": upload.filename,
        "count": len(result.boxes),
        "image": encoded_plot(result),
        "boxes": result.boxes.xyxy.cpu().tolist(),
    }


@app.route("/", methods=["GET", "POST"])
def home():
    confidence = request.form.get("confidence", "0.25")
    form_dimensions = {
        "width": request.form.get("width", ""),
        "depth": request.form.get("depth", ""),
        "height": request.form.get("height", ""),
    }
    if request.method == "GET":
        return render_template_string(
            PAGE,
            confidence=confidence,
            form_dimensions=form_dimensions,
            results=None,
            error=None,
        )

    try:
        threshold = float(confidence)
        if not 0.05 <= threshold <= 0.95:
            raise ValueError("Confidence threshold must be between 0.05 and 0.95.")
        uploads = [request.files.get("image1"), request.files.get("image2")]
        if any(upload is None or not upload.filename for upload in uploads):
            raise ValueError("Please upload both images.")
        results = [predict_upload(upload, threshold) for upload in uploads]
        dimensions = {
            name: int(value) if value else None for name, value in form_dimensions.items()
        }
        if any(value is not None and value <= 0 for value in dimensions.values()):
            raise ValueError("Stack dimensions must be positive integers.")
        estimate = estimate_stack(
            results[0]["boxes"],
            results[1]["boxes"],
            **dimensions,
        )
    except (FileNotFoundError, ValueError) as exc:
        return render_template_string(
            PAGE,
            confidence=confidence,
            form_dimensions=form_dimensions,
            results=None,
            error=str(exc),
        ), 400

    visible_detection_count = sum(int(result["count"]) for result in results)
    return render_template_string(
        PAGE,
        confidence=f"{threshold:.2f}",
        form_dimensions=form_dimensions,
        results=results,
        visible_detection_count=visible_detection_count,
        estimate=estimate,
        error=None,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
