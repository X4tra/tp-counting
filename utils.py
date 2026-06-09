import cv2
import numpy as np
from tracker import Tracker

tracker = Tracker()

area1 = [(126, 203), (72, 267), (474, 253), (448, 188)] 
area2 = [(594, 130), (540, 83), (421, 103), (448, 157)]

area1_ids = set()
area2_ids = set()


def visualize(image, detections):
    boxes = []

    # convert detections → tracker format [x, y, w, h]
    for det in detections:
        bbox = det["box"]
        x1, y1, x2, y2 = bbox
        boxes.append([x1, y1, x2 - x1, y2 - y1])

    tracked = tracker.update(boxes)

    for x, y, w, h, obj_id in tracked:

        x1, y1, x2, y2 = x, y, x + w, y + h
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # check area 1
        if cv2.pointPolygonTest(np.array(area1, np.int32), (cx, cy), False) >= 0:
            area1_ids.add(obj_id)
            cv2.circle(image, (cx, cy), 4, (255, 0, 255), -1)

        # check area 2
        if cv2.pointPolygonTest(np.array(area2, np.int32), (cx, cy), False) >= 0:
            area2_ids.add(obj_id)
            cv2.circle(image, (cx, cy), 4, (255, 0, 255), -1)
        

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"ID: {obj_id}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)

    # Print results to console as requested
    print(f"Vehicle Count - Area1: {len(area1_ids)} | Area2: {len(area2_ids)}", end='\r')

    cv2.polylines(image, [np.array(area1)], True, (255, 0, 0), 2)
    cv2.polylines(image, [np.array(area2)], True, (255, 0, 0), 2)

    # Draw counts on screen
    cv2.putText(image, f"Area1: {len(area1_ids)}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(image, f"Area2: {len(area2_ids)}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return image

