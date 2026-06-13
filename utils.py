import cv2
import numpy as np
from tracker import Tracker

# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
tracker = Tracker(iou_threshold=0.25, max_age=5, min_hits=2)

# ---------------------------------------------------------------------------
# Tripwire configuration
#
# LINE_X      — horizontal pixel position of the vertical counting line.
#               Set this to somewhere vehicles are clearly visible mid-frame.
#               Default: 480  (centre of a 960-wide frame)
#
# CROSS_MARGIN — how many pixels PAST the line the centroid must travel before
#               the crossing is confirmed. Prevents false triggers from
#               vehicles that briefly touch the line then back away, or from
#               detection jitter. A value of 10–20 px works well.
# ---------------------------------------------------------------------------
LINE_X       = 480
CROSS_MARGIN = 15     # pixels past the line required to confirm a crossing

LINE_START = (LINE_X, 0)
LINE_END   = (LINE_X, 720)   # matches DISPLAY_H in detect.py

# ---------------------------------------------------------------------------
# Per-vehicle crossing state
#
# For each tracked ID we store the x-coordinate from the frame it was FIRST
# seen. When the current cx differs from the origin by more than CROSS_MARGIN
# AND has crossed LINE_X, the vehicle is counted.
# ---------------------------------------------------------------------------
counted_ids:  set[int]        = set()   # IDs already counted — never revisited
origin_x:     dict[int, int]  = {}      # {obj_id: cx when first seen}

_prev_total: int = -1

# COCO vehicle class names
VEHICLE_CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Colours (BGR)
COL_LINE    = (0, 255, 255)   # cyan
COL_BOX     = (50, 220, 50)   # green  — not yet counted
COL_COUNTED = (80, 80, 255)   # red    — just crossed (flashes one frame)
COL_LABEL   = (255, 255, 0)   # yellow
COL_DOT     = (255, 0, 255)   # magenta centroid
COL_BANNER  = (20, 20, 20)    # banner background


def _draw_banner(image: np.ndarray, total: int) -> None:
    h, w = image.shape[:2]
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), COL_BANNER, -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)

    text = f"VEHICLES COUNTED: {total}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
    cv2.putText(image, text, ((w - tw) // 2, 34),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)


def _check_crossing(obj_id: int, cx: int) -> bool:
    """
    Return True the first time obj_id's centroid has travelled more than
    CROSS_MARGIN pixels past LINE_X from its origin side.

    Using the origin x (where the vehicle was first seen) rather than just
    the previous frame means we need sustained travel across the line, not
    a single-frame jitter.
    """
    if obj_id in counted_ids:
        return False   # already counted, skip entirely

    if obj_id not in origin_x:
        origin_x[obj_id] = cx
        return False

    ox = origin_x[obj_id]

    # Vehicle started LEFT of line and is now sufficiently RIGHT
    if ox < LINE_X and cx > LINE_X + CROSS_MARGIN:
        return True

    # Vehicle started RIGHT of line and is now sufficiently LEFT
    if ox > LINE_X and cx < LINE_X - CROSS_MARGIN:
        return True

    return False


def visualize(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    global _prev_total

    boxes   = [det["box"] for det in detections]
    tracked = tracker.update(boxes)

    det_lookup: dict[tuple, dict] = {
        (d["box"][0], d["box"][1], d["box"][2], d["box"][3]): d
        for d in detections
    }

    newly_counted: set[int] = set()

    for x1, y1, x2, y2, obj_id in tracked:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        if _check_crossing(obj_id, cx):
            counted_ids.add(obj_id)
            newly_counted.add(obj_id)

        # Draw
        box_col = COL_COUNTED if obj_id in newly_counted else COL_BOX
        cv2.rectangle(image, (x1, y1), (x2, y2), box_col, 2)
        cv2.circle(image, (cx, cy), 5, COL_DOT, -1)

        det = det_lookup.get((x1, y1, x2, y2))
        if det:
            cls   = VEHICLE_CLASS_NAMES.get(det["class_id"], "vehicle")
            label = f"#{obj_id} {cls} {det['score']:.2f}"
        else:
            label = f"#{obj_id}"

        cv2.putText(image, label, (x1, max(y1 - 5, 54)),
                    cv2.FONT_HERSHEY_PLAIN, 1.1, COL_LABEL, 1)

    # Tripwire
    cv2.line(image, LINE_START, LINE_END, COL_LINE, 2)
    cv2.putText(image, "counting line", (LINE_X + 6, 70),
                cv2.FONT_HERSHEY_PLAIN, 1.0, COL_LINE, 1)

    # Banner
    total = len(counted_ids)
    _draw_banner(image, total)

    if total != _prev_total:
        print(f"[Count] Total vehicles: {total}")
        _prev_total = total

    return image
