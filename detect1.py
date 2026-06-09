import argparse
import sys
import time

import cv2
import numpy as np

from ai_edge_litert.interpreter import Interpreter

import utils  # you can still keep your drawing utils

# -----------------------------
# LOAD TFLITE MODEL (NO tflite_support)
# -----------------------------
def load_model(model_path):
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def detect(interpreter, image, input_details, output_details, threshold=0.3):
    h, w = image.shape[:2]

    input_shape = input_details[0]['shape']
    input_img = cv2.resize(image, (input_shape[1], input_shape[2]))
    input_img = np.expand_dims(input_img, axis=0).astype(np.uint8)

    interpreter.set_tensor(input_details[0]['index'], input_img)
    interpreter.invoke()

    # SSD-style outputs (typical)
    boxes = interpreter.get_tensor(output_details[0]['index'])[0]
    classes = interpreter.get_tensor(output_details[1]['index'])[0]
    scores = interpreter.get_tensor(output_details[2]['index'])[0]

    results = []

    for i in range(len(scores)):
        if scores[i] > threshold:
            y1, x1, y2, x2 = boxes[i]
            results.append({
                "box": [
                    int(x1 * w),
                    int(y1 * h),
                    int(x2 * w),
                    int(y2 * h),
                ],
                "class_id": int(classes[i]),
                "score": float(scores[i])
            })

    return results



# -----------------------------
# MAIN LOOP
# -----------------------------
def run(model, camera_id, width, height, num_threads, enable_edgetpu, video):

    cap = cv2.VideoCapture(video)
    # cap = cv2.VideoCapture(camera_id)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    interpreter = load_model(model)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    counter, fps = 0, 0
    count = 0
    start_time = time.time()

    row_size = 20
    left_margin = 24
    text_color = (0, 0, 255)
    font_size = 1
    font_thickness = 1
    fps_avg_frame_count = 10

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        counter += 1

        image = cv2.flip(image, 1)
        image = cv2.resize(image, (600, 480))

        results = detect(interpreter, image, input_details, output_details, threshold=0.2)


        # Filter for vehicles (COCO classes: 2-car, 3-motorcycle, 5-bus, 7-truck)
        # Note: Depending on the model, these IDs might vary slightly (e.g. 1-indexed)
        vehicle_classes = [2, 3, 5, 7]
        vehicle_results = [r for r in results if r["class_id"] in vehicle_classes]

        # Use the visualization and tracking utility
        image = utils.visualize(image, vehicle_results)

        # FPS calculation
        if counter % fps_avg_frame_count == 0:
            end_time = time.time()
            fps = fps_avg_frame_count / (end_time - start_time)
            start_time = time.time()

        fps_text = f'FPS = {fps:.1f}'
        cv2.putText(image, fps_text, (left_margin, row_size),
                    cv2.FONT_HERSHEY_PLAIN,
                    font_size, text_color, font_thickness)
        

        cv2.imshow('Vehicle Counter', image)


        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    # Final results
    print("\n" + "="*30)
    print("FINAL RESULTS")
    print(f"Total Vehicles (Area 1): {len(utils.area1_ids)}")
    print(f"Total Vehicles (Area 2): {len(utils.area2_ids)}")
    print("="*30)



# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', default='efficientdet_lite0.tflite')
    parser.add_argument('--cameraId', type=int, default=0)
    parser.add_argument('--frameWidth', type=int, default=640)
    parser.add_argument('--frameHeight', type=int, default=480)
    parser.add_argument('--numThreads', type=int, default=4)
    parser.add_argument('--enableEdgeTPU', action='store_true')
    parser.add_argument('--video', type=str, default='finalvehicle.mp4')

    args = parser.parse_args()

    run(args.model,
        args.cameraId,
        args.frameWidth,
        args.frameHeight,
        args.numThreads,
        args.enableEdgeTPU,
        args.video)


if __name__ == '__main__':
    main()
