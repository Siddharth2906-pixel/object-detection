import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
CLASS_FILE = BASE_DIR / "coco.names"
WEIGHT_PATH = BASE_DIR / "frozen_inference_graph.pb"
CONFIG_PATH = BASE_DIR / "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# Load model and class labels once at startup
for required_file in (CLASS_FILE, WEIGHT_PATH, CONFIG_PATH):
    if not required_file.is_file():
        raise FileNotFoundError(f"Required file not found: {required_file}")

CLASS_NAMES = [
    line.strip()
    for line in CLASS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

net = cv2.dnn_DetectionModel(str(WEIGHT_PATH), str(CONFIG_PATH))
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

model_lock = threading.Lock()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image received"), 400

    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify(error="Empty image file"), 400

    img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="Could not read this image file"), 400

    try:
        conf = float(request.form.get("conf", 0.5))
    except (TypeError, ValueError):
        return jsonify(error="Invalid confidence threshold"), 400

    conf = max(0.05, min(1.0, conf))

    start = time.perf_counter()
    with model_lock:
        ids, confs, boxes = net.detect(img, confThreshold=conf, nmsThreshold=0.4)
    ms = round((time.perf_counter() - start) * 1000)

    detections = []
    if ids is not None and len(ids) != 0:
        flat_ids = np.asarray(ids).flatten()
        flat_confs = np.asarray(confs).flatten()
        flat_boxes = np.asarray(boxes).reshape(-1, 4)
        for cid, c, b in zip(flat_ids, flat_confs, flat_boxes):
            idx = int(cid)
            name = CLASS_NAMES[idx - 1] if 0 < idx <= len(CLASS_NAMES) else str(idx)
            detections.append(
                {
                    "label": name,
                    "conf": round(float(c), 3),
                    "box": [int(v) for v in b],
                }
            )

    h, w = img.shape[:2]
    return jsonify(detections=detections, width=w, height=h, ms=ms)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
