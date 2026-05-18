# detector.py
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from labels import get_label, get_color

class ObjectDetector:
    def __init__(self, confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.MODEL_URL = (
            "https://tfhub.dev/tensorflow/"
            "ssd_mobilenet_v2/2"
        )

    def load_model(self):
        print("=" * 50)
        print("   Loading Object Detection Model...")
        print("   Please wait...")
        print("=" * 50)
        self.model = hub.load(self.MODEL_URL)
        print("=" * 50)
        print("   Model Loaded Successfully!")
        print("=" * 50)
        return self.model

    def preprocess_image(self, image_array):
        input_tensor = tf.convert_to_tensor(
            image_array,
            dtype=tf.uint8
        )
        input_tensor = input_tensor[tf.newaxis, ...]
        return input_tensor

    def detect(self, image_array):
        if self.model is None:
            print("Model not loaded! Call load_model() first.")
            return []

        input_tensor = self.preprocess_image(image_array)
        results      = self.model(input_tensor)

        boxes      = results["detection_boxes"][0].numpy()
        scores     = results["detection_scores"][0].numpy()
        classes    = results["detection_classes"][0].numpy()
        num_detect = int(results["num_detections"][0])

        detections = []
        for i in range(num_detect):
            score = float(scores[i])
            if score >= self.confidence_threshold:
                class_id = int(classes[i])
                label    = get_label(class_id)
                color    = get_color(label)
                box      = boxes[i]

                detections.append({
                    "label":    label,
                    "score":    score,
                    "class_id": class_id,
                    "box":      box,
                    "color":    color
                })

        return detections

    def print_detections(self, detections):
        if not detections:
            print("No objects detected!")
            return

        print("\n" + "=" * 45)
        print(f"   Detected {len(detections)} Objects")
        print("=" * 45)

        for i, det in enumerate(detections):
            print(
                f"  {i+1}. "
                f"{det['label']:<20} "
                f"Confidence: {det['score']:.1%}"
            )
        print("=" * 45)