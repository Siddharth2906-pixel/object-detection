# Real-Time Object Detection (SSD MobileNet V3 + OpenCV)

A lightweight, real-time object detection application built with **Python**, **OpenCV DNN**, and the **SSD MobileNet V3 (COCO)** pre-trained model. It detects 91 COCO object classes live from your webcam, or from video files and static images.

## Features

- **Live Webcam Detection** with automatic OS camera backend selection (`DirectShow` / `MSMF` fallback on Windows)
- **91 COCO Object Classes** loaded from [`ods/coco.names`](ods/coco.names)
- **Non-Maximum Suppression (NMS)** & confidence score labels on bounding boxes
- **Live FPS & Object Counter** overlay on video streams
- **Flexible Inputs**: works with webcams (`--source 0`), video files, or images, and can save annotated outputs (`--output`)
- **Path-Independent Execution**: run from either the repository root or inside `ods/`

## Project Structure

```text
object-detection/
├── .gitignore
├── README.md
├── requirements.txt
└── ods/
    ├── .gitignore
    ├── README.md
    ├── coco.names
    ├── frozen_inference_graph.pb
    ├── main.py
    └── ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt
```

## Prerequisites

- Python **3.10+**
- A working webcam (for live camera mode)

> **Note:** Make sure `opencv-python` (not `opencv-python-headless`) is installed so `cv2.imshow` can display the live detection window.

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Siddharth2906-pixel/object-detection.git
   cd object-detection
   ```

2. **Create and activate a virtual environment** (recommended)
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

## Usage

### Run Live Webcam Detection

From the repository root:
```bash
python ods/main.py
```

Or from inside `ods/`:
```bash
cd ods
python main.py
```

Press **`q`** or **`Esc`** (or close the window) to stop the live stream.

### Additional Options

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Camera index (`0`, `1`, ...) or path to an image/video file |
| `--conf` | `0.5` | Detection confidence threshold (`0.0` to `1.0`) |
| `--nms` | `0.45` | Non-Maximum Suppression IoU threshold (`0.0` to `1.0`) |
| `--width` | `640` | Webcam frame width in pixels |
| `--height` | `480` | Webcam frame height in pixels |
| `--brightness` | `None` | Optional webcam brightness override |
| `--output` | `None` | Optional path to save annotated image or `.mp4` video |
| `--no-display` | `False` | Run without opening a GUI window |

**Examples:**
```bash
# Use external camera index 1 with a lower confidence threshold
python ods/main.py --source 1 --conf 0.45

# Run detection on a video file and save the annotated output
python ods/main.py --source sample.mp4 --output output.mp4

# Run detection on a single image
python ods/main.py --source photo.jpg --output detected.jpg
```

## Troubleshooting

- **Camera fails to open / black screen:**
  - Close other apps using the camera (Zoom, Teams, browser tabs, Camera app).
  - On Windows, verify **Settings > Privacy & security > Camera** allows desktop apps to access your camera.
  - Try another camera index with `--source 1`.
- **`cv2.imshow` error or window doesn't appear:**
  - Ensure `opencv-python` (not `opencv-python-headless`) is installed:
    ```bash
    pip uninstall -y opencv-python-headless
    pip install opencv-python
    ```
