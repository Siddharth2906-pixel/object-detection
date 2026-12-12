import atexit
import base64
import os
import sys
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
camera_lock = threading.Lock()
server_cap: cv2.VideoCapture | None = None


def release_server_camera() -> None:
    """Release the server-side OpenCV webcam handle if open."""
    global server_cap
    with camera_lock:
        if server_cap is not None:
            server_cap.release()
            server_cap = None


atexit.register(release_server_camera)


def open_server_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """Open local webcam for environments where browser getUserMedia is unavailable."""
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if sys.platform.startswith("win")
        else [cv2.CAP_ANY]
    )
    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
        cap.release()
    raise RuntimeError(
        "Camera could not be opened. Allow camera access and make sure no other app is using it."
    )


def run_detection(img: np.ndarray, conf: float) -> tuple[list[dict], int, int, int]:
    """Run thread-safe object detection on an image array."""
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
    return detections, w, h, ms


def parse_conf(raw_value: str | None) -> float:
    conf = float(raw_value if raw_value is not None else 0.5)
    return max(0.05, min(1.0, conf))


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
        conf = parse_conf(request.form.get("conf"))
    except (TypeError, ValueError):
        return jsonify(error="Invalid confidence threshold"), 400

    detections, w, h, ms = run_detection(img, conf)
    return jsonify(detections=detections, width=w, height=h, ms=ms)


@app.route("/camera/start", methods=["POST"])
def camera_start():
    global server_cap
    with camera_lock:
        if server_cap is not None and server_cap.isOpened():
            return jsonify(ok=True)
        try:
            server_cap = open_server_camera(0)
        except Exception as exc:
            server_cap = None
            return jsonify(error=str(exc)), 500
    return jsonify(ok=True)


@app.route("/camera/frame", methods=["GET"])
def camera_frame():
    try:
        conf = parse_conf(request.args.get("conf"))
    except (TypeError, ValueError):
        return jsonify(error="Invalid confidence threshold"), 400

    with camera_lock:
        if server_cap is None or not server_cap.isOpened():
            return jsonify(error="Camera is not running"), 400
        ok, frame = server_cap.read()

    if not ok or frame is None or frame.size == 0:
        return jsonify(error="Failed to capture camera frame"), 500

    detections, w, h, ms = run_detection(frame, conf)
    encoded_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not encoded_ok:
        return jsonify(error="Failed to encode camera frame"), 500

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify(
        image=f"data:image/jpeg;base64,{b64}",
        detections=detections,
        width=w,
        height=h,
        ms=ms,
    )


@app.route("/camera/stop", methods=["POST"])
def camera_stop():
    release_server_camera()
    return jsonify(ok=True)


if __name__ == "__main__":
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    host = os.environ.get("HOST", default_host)
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
