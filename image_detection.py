# image_detection.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

def draw_detections(image_array, detections):
    annotated      = image_array.copy()
    height, width  = annotated.shape[:2]

    for det in detections:
        box   = det["box"]
        label = det["label"]
        score = det["score"]
        color = det["color"]

        ymin = int(box[0] * height)
        xmin = int(box[1] * width)
        ymax = int(box[2] * height)
        xmax = int(box[3] * width)

        cv2.rectangle(
            annotated,
            (xmin, ymin),
            (xmax, ymax),
            color, 2
        )

        label_text    = f"{label}: {score:.0%}"
        (tw, th), _   = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, 2
        )

        cv2.rectangle(
            annotated,
            (xmin, ymin - th - 10),
            (xmin + tw, ymin),
            color, -1
        )

        cv2.putText(
            annotated,
            label_text,
            (xmin, ymin - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    return annotated

def detect_image(detector, image_path, save_output=True):
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return []

    print(f"\nProcessing: {image_path}")

    image       = Image.open(image_path).convert("RGB")
    image_array = np.array(image)

    print(f"Image Size: {image_array.shape[1]}x"
          f"{image_array.shape[0]}")

    detections = detector.detect(image_array)
    detector.print_detections(detections)

    annotated = draw_detections(image_array, detections)

    if save_output:
        os.makedirs("output", exist_ok=True)
        filename    = os.path.basename(image_path)
        output_path = f"output/detected_{filename}"
        output_bgr  = cv2.cvtColor(
            annotated,
            cv2.COLOR_RGB2BGR
        )
        cv2.imwrite(output_path, output_bgr)
        print(f"Saved to: {output_path}")

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated)
    plt.title(
        f"Detected {len(detections)} Objects",
        fontsize=14,
        fontweight="bold"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return detections

def detect_multiple_images(detector, image_folder):
    extensions = (".jpg", ".jpeg", ".png", ".bmp")
    images     = [
        f for f in os.listdir(image_folder)
        if f.lower().endswith(extensions)
    ]

    if not images:
        print(f"No images found in {image_folder}")
        return

    print(f"\nFound {len(images)} images")

    all_results = {}
    for image_file in images:
        image_path = os.path.join(image_folder, image_file)
        detections = detect_image(detector, image_path)
        all_results[image_file] = detections

    print("\n" + "=" * 45)
    print("   DETECTION SUMMARY")
    print("=" * 45)
    for img, dets in all_results.items():
        print(f"  {img:<30} {len(dets)} objects")
    print("=" * 45)