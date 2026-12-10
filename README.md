# Object Detection System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-e5368b?style=for-the-badge)](https://siddharth2906-pixel.github.io/object-detection/)

> **Live Web App (GitHub Pages):** **[https://siddharth2906-pixel.github.io/object-detection/](https://siddharth2906-pixel.github.io/object-detection/)**

A real-time object detection project featuring both:
- **Browser-Native Live Demo ([`index.html`](index.html)):** Runs directly on **GitHub Pages** using **TensorFlow.js + COCO-SSD** (no backend server required).
- **Python Flask Web App & Desktop CLI (`ods/`):** Powered by **Flask**, **OpenCV DNN**, and **SSD MobileNet V3 (COCO)** (`frozen_inference_graph.pb`).

## Features

- **Live Camera Mode:** Real-time webcam detection with bounding boxes, confidence scores, live FPS, latency (`ms / frame`), and per-class object counts.
- **Upload Image Mode:** Drag-and-drop or select JPG, PNG, or WEBP images, dynamically adjust the confidence threshold slider, and save annotated PNG results.
- **Standalone Desktop Mode (`ods/main.py`):** Direct OpenCV HighGUI window for local webcam, video file, or single-image detection.
- **91 COCO Object Classes** loaded from [`ods/coco.names`](ods/coco.names).
- **Cloud-Ready Flask Backend:** Configured with `0.0.0.0:$PORT`, `/health` check endpoint, thread-safe model inference lock, `Procfile`, and environment-marked `requirements.txt`.

## Project Structure

```text
object-detection/
├── .gitignore
├── index.html          # Browser-native live demo (GitHub Pages)
├── Procfile            # Gunicorn start config for Render / Railway
├── README.md
├── requirements.txt
└── ods/
    ├── .gitignore
    ├── README.md
    ├── app.py          # Flask + OpenCV web server
    ├── coco.names
    ├── frozen_inference_graph.pb
    ├── main.py         # Standalone OpenCV CLI / webcam detector
    ├── requirements.txt
    ├── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt
    └── templates/
        └── index.html
```

## Run Locally (Web App)

1. **Clone the repository**
   ```bash
   git clone https://github.com/Siddharth2906-pixel/object-detection.git
   cd object-detection
   ```

2. **Create and activate a virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the Flask server**
   ```bash
   python ods/app.py
   ```
   Or from inside `ods/`:
   ```bash
   cd ods
   python app.py
   ```

5. **Open in your browser**
   Visit [http://127.0.0.1:5000](http://127.0.0.1:5000)

   > **Important:** Use `http://127.0.0.1:5000` or `http://localhost:5000` (or HTTPS when hosted). Browsers block webcam access (`navigator.mediaDevices.getUserMedia`) on plain `http://` LAN IP addresses.

## Run Standalone Desktop Script (`ods/main.py`)

If you want to run detection directly in an OpenCV window without the web UI:

```bash
pip install -r ods/requirements.txt
python ods/main.py
```

Press **`q`** or **`Esc`** to quit. Optional flags:
- `--source 1` — switch webcam index or pass an image/video path
- `--conf 0.5` — confidence threshold (`0.0`–`1.0`)
- `--nms 0.45` — Non-Maximum Suppression IoU threshold (`0.0`–`1.0`)
- `--output out.mp4` — save annotated output

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the web interface |
| `GET` | `/health` | Returns `{"status": "ok"}` for health checks |
| `POST` | `/detect` | Accepts multipart form `image` + optional `conf` (`0.05`–`1.0`); returns `{detections, width, height, ms}` |

## Deploying Live (Render / Railway)

Because this project runs Python + OpenCV on the backend, it cannot be hosted on static-only hosts like GitHub Pages. Deploy it on a Python web host such as **Render** or **Railway**:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn --chdir ods app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4` (already configured in [`Procfile`](Procfile))
- Note: Root [`requirements.txt`](requirements.txt) automatically installs `opencv-python-headless` on Linux hosts so OpenCV runs cleanly without X11/OpenGL system libraries.

## Troubleshooting

- **Browser says camera could not start:** Ensure no other app is using the webcam, allow camera permissions in the browser, and open the app on `http://127.0.0.1:5000` (or `https://...` when deployed).
- **No objects detected:** Lower the **Confidence threshold** slider (e.g., to `35%–45%`) and check lighting.
