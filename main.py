# main.py
import os
from detector import ObjectDetector
from image_detection import detect_image, detect_multiple_images
from webcam_detection import run_webcam_detection

def print_menu():
    print("\n" + "=" * 50)
    print("   OBJECT DETECTION SYSTEM")
    print("   Powered by TensorFlow + SSD MobileNetV2")
    print("=" * 50)
    print("   1. Detect Objects in Single Image")
    print("   2. Detect Objects in Multiple Images")
    print("   3. Real-Time Webcam Detection")
    print("   4. Exit")
    print("=" * 50)

def main():
    os.makedirs("output", exist_ok=True)
    os.makedirs("images", exist_ok=True)

    detector = ObjectDetector(confidence_threshold=0.5)
    detector.load_model()

    while True:
        print_menu()
        choice = input("\n   Enter your choice (1-4): ").strip()

        if choice == "1":
            image_path = input(
                "\n   Enter image path: "
            ).strip()
            detect_image(detector, image_path)

        elif choice == "2":
            folder = input(
                "\n   Enter folder path "
                "(press Enter for images/): "
            ).strip()
            if not folder:
                folder = "images"
            detect_multiple_images(detector, folder)

        elif choice == "3":
            run_webcam_detection(detector, camera_id=0)

        elif choice == "4":
            print("\nGoodbye!")
            break

        else:
            print("\nInvalid choice! Enter 1, 2, 3, or 4")

if __name__ == "__main__":
    main()