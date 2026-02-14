#detect_image.py
from ultralytics import YOLO
import cv2
import os
from collections import Counter

MODEL_PATHS = {
    "coco": "Yolo-Weights/yolov8m.pt",  # ensure these are correct relative to app.py
    "chess": "Yolo-Weights/best (1).pt",
}

def load_model(model_choice="coco"):
    """Smart loader that handles COCO or custom models like 'best.pt'"""
    model_choice = model_choice.lower().strip()
    print(f"\n[DEBUG] Requested model: {model_choice}")

    if "chess" in model_choice or "best" in model_choice:
        model_path = "Yolo-Weights/best (1).pt"
        chosen = "chess"
    else:
        model_path = "Yolo-Weights/yolov8m.pt"
        chosen = "coco"

    print(f"[DEBUG] Loading model '{chosen}' from {model_path}\n")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model path does not exist: {model_path}")

    return YOLO(model_path)


def process_image(image_path, result_folder="static/results", model_choice="coco"):
    print(f"[DEBUG] Starting detection using model: {model_choice}")
    print(f"[DEBUG] Image path: {image_path}")

    # Load model
    model = load_model(model_choice)

    # Run YOLO
    img = cv2.imread(image_path)
    results = model(img)

    # Annotate results
    annotated_img = results[0].plot()

    # Count detections
    class_ids = results[0].boxes.cls.cpu().numpy().astype(int).tolist() if len(results[0].boxes) else []
    class_names = [results[0].names[cid] for cid in class_ids]
    counts = dict(Counter(class_names))

    print(f"[DEBUG] Detections found: {counts}")

    # Save result
    output_path = os.path.join(result_folder, os.path.basename(image_path))
    cv2.imwrite(output_path, annotated_img)

    print(f"[DEBUG] Saved output: {output_path}\n")
    return output_path, counts
