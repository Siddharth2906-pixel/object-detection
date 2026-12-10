import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLASS_FILE = BASE_DIR / "coco.names"
CONFIG_PATH = BASE_DIR / "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
WEIGHT_PATH = BASE_DIR / "frozen_inference_graph.pb"
WINDOW_NAME = "Live Object Detection"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def load_class_names(path: Path) -> list[str]:
    """Load non-empty COCO class labels from disk."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_model(weight_path: Path, config_path: Path) -> cv2.dnn_DetectionModel:
    """Initialize the OpenCV SSD MobileNet V3 detection model."""
    for file_path in (weight_path, config_path):
        if not file_path.is_file():
            raise FileNotFoundError(f"Required model file not found: {file_path}")

    net = cv2.dnn_DetectionModel(str(weight_path), str(config_path))
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)
    return net


def open_camera(
    camera_index: int,
    width: int,
    height: int,
    brightness: float | None = None,
) -> cv2.VideoCapture:
    """Open a webcam using the most reliable backend for the current OS."""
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

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if brightness is not None:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)

        success, frame = cap.read()
        if success and frame is not None and frame.size > 0:
            return cap

        cap.release()

    raise RuntimeError(
        f"Unable to open camera index {camera_index}. "
        "Check that a webcam is connected, not used by another app, and camera permissions are enabled."
    )


def detect_and_annotate(
    frame: np.ndarray,
    net: cv2.dnn_DetectionModel,
    class_names: list[str],
    conf_threshold: float,
    nms_threshold: float,
) -> tuple[np.ndarray, int]:
    """Run object detection on a single frame and draw bounding boxes and labels."""
    annotated = frame.copy()
    class_ids, confidences, boxes = net.detect(
        annotated, confThreshold=conf_threshold, nmsThreshold=nms_threshold
    )

    if class_ids is None or len(class_ids) == 0:
        return annotated, 0

    flat_ids = np.asarray(class_ids).flatten()
    flat_confs = np.asarray(confidences).flatten()
    flat_boxes = np.asarray(boxes).reshape(-1, 4)

    for class_id, confidence, box in zip(flat_ids, flat_confs, flat_boxes):
        x, y, w, h = (int(v) for v in box)
        idx = int(class_id) - 1
        name = class_names[idx].upper() if 0 <= idx < len(class_names) else f"CLASS {class_id}"
        label = f"{name} {confidence * 100:.0f}%"

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color=(0, 255, 0), thickness=2)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_y = max(y, text_h + 10)
        cv2.rectangle(
            annotated,
            (x, label_y - text_h - 10),
            (x + text_w + 10, label_y + baseline - 4),
            color=(0, 255, 0),
            thickness=cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (x + 5, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated, len(flat_ids)


def run_image(
    image_path: Path,
    net: cv2.dnn_DetectionModel,
    class_names: list[str],
    conf_threshold: float,
    nms_threshold: float,
    no_display: bool,
    output_path: Path | None,
) -> None:
    """Run object detection on a static image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    annotated, count = detect_and_annotate(
        frame, net, class_names, conf_threshold, nms_threshold
    )
    print(f"Detected {count} object(s) in {image_path.name}.")

    if output_path is not None:
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved annotated output to {output_path}")

    if not no_display:
        cv2.imshow(WINDOW_NAME, annotated)
        print("Press any key in the output window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video_stream(
    source: str,
    net: cv2.dnn_DetectionModel,
    class_names: list[str],
    conf_threshold: float,
    nms_threshold: float,
    width: int,
    height: int,
    brightness: float | None,
    no_display: bool,
    output_path: Path | None,
) -> None:
    """Run live object detection on a webcam stream or video file."""
    is_camera = source.isdigit()
    if is_camera:
        cap = open_camera(int(source), width, height, brightness)
    else:
        video_path = Path(source)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {video_path}")

    writer = None
    consecutive_failures = 0
    prev_time = time.perf_counter()

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None or frame.size == 0:
                if not is_camera:
                    break
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    raise RuntimeError("Lost connection to camera stream.")
                continue

            consecutive_failures = 0
            annotated, count = detect_and_annotate(
                frame, net, class_names, conf_threshold, nms_threshold
            )

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Objects: {count} | Press 'q' to quit",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if output_path is not None:
                if writer is None:
                    h, w = annotated.shape[:2]
                    source_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_path), fourcc, source_fps, (w, h))
                writer.write(annotated)

            if not no_display:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not no_display:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time object detection using OpenCV DNN and SSD MobileNet V3."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0, 1) or path to an image/video file. Default: 0",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold between 0 and 1. Default: 0.5",
    )
    parser.add_argument(
        "--nms",
        type=float,
        default=0.45,
        help="Non-Maximum Suppression IoU threshold. Default: 0.45",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Webcam frame width in pixels. Default: 640",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Webcam frame height in pixels. Default: 480",
    )
    parser.add_argument(
        "--brightness",
        type=float,
        default=None,
        help="Optional webcam brightness value (driver-dependent).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save annotated image or video output.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening a GUI window (useful for headless testing).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not 0.0 <= args.conf <= 1.0:
        print("Error: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 1
    if not 0.0 <= args.nms <= 1.0:
        print("Error: --nms must be between 0.0 and 1.0.", file=sys.stderr)
        return 1

    if not CLASS_FILE.is_file():
        print(f"Error: Class labels file not found: {CLASS_FILE}", file=sys.stderr)
        return 1

    try:
        class_names = load_class_names(CLASS_FILE)
        net = load_model(WEIGHT_PATH, CONFIG_PATH)

        source_path = Path(args.source)
        if not args.source.isdigit() and source_path.suffix.lower() in IMAGE_EXTENSIONS:
            if not source_path.is_file():
                raise FileNotFoundError(f"Image file not found: {source_path}")
            run_image(
                source_path,
                net,
                class_names,
                args.conf,
                args.nms,
                args.no_display,
                args.output,
            )
        else:
            run_video_stream(
                args.source,
                net,
                class_names,
                args.conf,
                args.nms,
                args.width,
                args.height,
                args.brightness,
                args.no_display,
                args.output,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
