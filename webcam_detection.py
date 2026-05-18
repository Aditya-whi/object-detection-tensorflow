# webcam_detection.py
import cv2
import numpy as np
import time
import os

def run_webcam_detection(detector, camera_id=0):
    print("\n" + "=" * 50)
    print("   Starting Real-Time Detection")
    print("   Press Q to Quit")
    print("   Press S to Save Screenshot")
    print("   Press P to Pause or Resume")
    print("=" * 50)

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("Cannot open webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps_start_time = time.time()
    fps_counter    = 0
    fps            = 0
    paused         = False
    screenshot_num = 0
    frame          = None

    while True:
        if not paused:
            ret, frame = cap.read()

            if not ret:
                print("Cannot read from webcam!")
                break

            rgb_frame  = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
            detections = detector.detect(rgb_frame)
            height, width = frame.shape[:2]

            for det in detections:
                box   = det["box"]
                label = det["label"]
                score = det["score"]
                color = det["color"]

                ymin = int(box[0] * height)
                xmin = int(box[1] * width)
                ymax = int(box[2] * height)
                xmax = int(box[3] * width)

                bgr_color = (color[2], color[1], color[0])

                cv2.rectangle(
                    frame,
                    (xmin, ymin),
                    (xmax, ymax),
                    bgr_color, 2
                )

                label_text  = f"{label}: {score:.0%}"
                (tw, th), _ = cv2.getTextSize(
                    label_text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, 1
                )

                cv2.rectangle(
                    frame,
                    (xmin, ymin - th - 8),
                    (xmin + tw, ymin),
                    bgr_color, -1
                )

                cv2.putText(
                    frame,
                    label_text,
                    (xmin, ymin - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

            fps_counter += 1
            elapsed      = time.time() - fps_start_time

            if elapsed >= 1.0:
                fps            = fps_counter / elapsed
                fps_counter    = 0
                fps_start_time = time.time()

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Objects: {len(detections)}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                "Q=Quit | S=Save | P=Pause",
                (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        else:
            if frame is not None:
                cv2.putText(
                    frame,
                    "PAUSED - Press P to Resume",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2
                )

        if frame is not None:
            cv2.imshow("Object Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("\nQuitting...")
            break

        elif key == ord("s"):
            if frame is not None:
                os.makedirs("output", exist_ok=True)
                screenshot_num += 1
                path = f"output/screenshot_{screenshot_num}.jpg"
                cv2.imwrite(path, frame)
                print(f"Screenshot saved: {path}")

        elif key == ord("p"):
            paused = not paused
            status = "Paused" if paused else "Resumed"
            print(f"{status}")

    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped successfully")