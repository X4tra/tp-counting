"""
detect.py  —  Vehicle detector + zone counter for Raspberry Pi 4
================================================================

Detection backend
-----------------
Uses YOLOv8n (Ultralytics) which outperforms EfficientDet-Lite0 on vehicle
classes while remaining fast enough for real-time use on a Pi 4.

For best Pi 4 performance export the model to NCNN once on your desktop:
    pip install ultralytics
    yolo export model=yolov8n.pt format=ncnn imgsz=320

Then copy the resulting `yolov8n_ncnn_model/` folder next to this script and
pass --model yolov8n_ncnn_model  (the folder, not a .pt file).
The NCNN backend avoids PyTorch entirely and runs ~2–3× faster on ARM.

If you only have the .pt file that is fine too; Ultralytics will use it
directly (slower but still works).

Input sources  (--source)
--------------------------
  finalvehicle.mp4      prerecorded file  ← default while testing
  0                     first USB / CSI camera (OpenCV)
  picamera              Raspberry Pi camera module via Picamera2 library
                        (requires:  sudo apt install python3-picamera2)

Usage examples
--------------
  python detect.py                                   # prerecorded video
  python detect.py --source 0                        # USB / CSI cam via OpenCV
  python detect.py --source picamera                 # Pi cam via Picamera2
  python detect.py --source picamera --no-flip       # disable horizontal flip
  python detect.py --model yolov8n_ncnn_model        # NCNN model (faster)
  python detect.py --frame-skip 3 --conf 0.35        # tuning options
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import utils  # zone-counting + drawing helpers (see utils.py)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# COCO class IDs we care about — everything else is ignored
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck

# Display resolution — keep small on Pi to reduce drawing overhead
DISPLAY_W, DISPLAY_H = 960, 720

# YOLO inference resolution — 320 is the sweet spot for Pi 4 speed vs accuracy
YOLO_IMGSZ = 320


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_yolo(model_path: str):
    """
    Load a YOLOv8 model (NCNN folder or .pt file).
    Returns an Ultralytics YOLO object.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit(
            "ERROR: 'ultralytics' package not found.\n"
            "Install it with:  pip install ultralytics"
        )

    model = YOLO(model_path)
    print(f"[Model] Loaded: {model_path}")
    return model


def detect_yolo(model, image: np.ndarray, conf: float) -> list[dict]:
    """
    Run YOLOv8 inference on a single BGR frame.

    Returns a list of dicts:
        { 'box': [x1, y1, x2, y2], 'class_id': int, 'score': float }

    Only vehicle classes are returned (VEHICLE_CLASS_IDS).
    """
    # imgsz=320 keeps inference fast; verbose=False silences per-frame logs
    results = model(image, imgsz=YOLO_IMGSZ, conf=conf, verbose=False)

    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASS_IDS:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])
            detections.append({
                "box": [x1, y1, x2, y2],
                "class_id": cls_id,
                "score": score,
            })

    return detections


# ---------------------------------------------------------------------------
# Camera / video source helpers
# ---------------------------------------------------------------------------

def open_picamera(width: int, height: int):
    """
    Open the Raspberry Pi camera module via Picamera2.
    Returns a Picamera2 instance (already started).

    Requires:  sudo apt install python3-picamera2
    """
    try:
        from picamera2 import Picamera2  # type: ignore
    except ImportError:
        sys.exit(
            "ERROR: picamera2 not found.\n"
            "Install it with:  sudo apt install python3-picamera2\n"
            "Or use  --source 0  to use the camera via OpenCV instead."
        )

    picam = Picamera2()
    config = picam.create_video_configuration(
        main={"size": (width, height), "format": "BGR888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(0.5)  # let the sensor warm up
    print("[Camera] Picamera2 started")
    return picam


def read_picamera_frame(picam) -> tuple[bool, np.ndarray]:
    """Capture one frame from a Picamera2 instance."""
    frame = picam.capture_array()
    return True, frame


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args):
    # --- Open source ---
    use_picamera = (args.source.lower() == "picamera")

    if use_picamera:
        picam = open_picamera(DISPLAY_W, DISPLAY_H)
        cap = None
    else:
        # ------------------------------------------------------------------ #
        # VIDEO SOURCE SELECTION                                               #
        #                                                                      #
        # To switch to a live camera, change the line below to one of:        #
        #   cap = cv2.VideoCapture(0)      — USB cam or CSI cam via OpenCV    #
        #   cap = cv2.VideoCapture(int(args.source))  — uses --source ID      #
        # ------------------------------------------------------------------ #
        source = args.source

        # Try to convert to an integer (camera index) if the string is a digit
        if source.isdigit():
            source = int(source)

        cap = cv2.VideoCapture(source)          # ← prerecorded file (default)
        # cap = cv2.VideoCapture(int(source))   # ← live camera (uncomment)

        if not cap.isOpened():
            sys.exit(f"ERROR: Cannot open source '{args.source}'")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)
        picam = None

    # --- Load model ---
    model = load_yolo(args.model)

    # --- FPS bookkeeping ---
    fps = 0.0
    fps_counter = 0
    fps_timer = time.time()
    FPS_WINDOW = 10  # average FPS over this many processed frames

    raw_frame_count = 0   # counts every frame read (for frame-skip logic)
    last_annotated = None  # cache: last fully processed+annotated frame

    print("[Detector] Starting.  Press ESC to quit.")

    while True:
        # --- Read frame ---
        if use_picamera:
            success, image = read_picamera_frame(picam)
        else:
            success, image = cap.read()

        if not success or image is None:
            print("[Info] End of stream or read error — exiting.")
            break

        raw_frame_count += 1

        # --- Frame skip (reduces CPU load on Pi) ---
        # On skipped frames, redisplay the last annotated frame so the window
        # stays steady instead of flickering between annotated and raw images.
        if raw_frame_count % args.frame_skip != 0:
            if last_annotated is not None:
                cv2.imshow("Vehicle Detector", last_annotated)
            if cv2.waitKey(1) == 27:
                break
            continue

        # --- Pre-process ---
        # Flip horizontally if needed (e.g. mirror-mounted camera).
        # Disable with --no-flip for prerecorded footage or correctly-mounted cams.
        if args.flip:
            image = cv2.flip(image, 1)

        # Ensure consistent display size
        image = cv2.resize(image, (DISPLAY_W, DISPLAY_H))

        # --- Detect ---
        detections = detect_yolo(model, image, args.conf)

        # --- Visualize (tracking + zone counting inside utils) ---
        image = utils.visualize(image, detections)

        # --- FPS overlay ---
        fps_counter += 1
        if fps_counter >= FPS_WINDOW:
            elapsed = time.time() - fps_timer
            fps = FPS_WINDOW / elapsed
            fps_timer = time.time()
            fps_counter = 0

        cv2.putText(image, f"FPS {fps:.1f}", (10, 20),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 255), 2)

        # Cache this frame so skipped frames have something stable to show
        last_annotated = image

        # --- Display ---
        cv2.imshow("Vehicle Detector", image)
        if cv2.waitKey(1) == 27:  # ESC to quit
            break

    # --- Cleanup ---
    if cap is not None:
        cap.release()
    if use_picamera and picam is not None:
        picam.stop()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Vehicle detector + zone counter (YOLOv8, Raspberry Pi)"
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to YOLOv8 model (.pt file or NCNN folder). "
             "Default: yolov8n.pt",
    )
    parser.add_argument(
        "--source",
        default="finalvehicle.mp4",
        help="Video source: path to video file, camera index (0,1,...), "
             "or 'picamera' for Pi camera module. Default: finalvehicle.mp4",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.30,
        help="Detection confidence threshold (0–1). Default: 0.30",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="Run inference on every Nth frame to save CPU. Default: 2",
    )
    parser.add_argument(
        "--no-flip",
        dest="flip",
        action="store_false",
        default=True,
        help="Disable horizontal flip (useful for prerecorded footage). "
             "Default: flip is ON",
    )

    args = parser.parse_args()

    # Validate frame-skip
    if args.frame_skip < 1:
        parser.error("--frame-skip must be >= 1")

    run(args)


if __name__ == "__main__":
    main()
