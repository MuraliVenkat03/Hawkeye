#detect_video.py
from ultralytics import YOLO
import cv2
import os
from collections import Counter
import numpy as np
import math

# Define available models and their paths
MODEL_PATHS = {
    "coco": "Yolo-Weights/yolov8m.pt",     # Default COCO model
    "chess": "Yolo-Weights/best (1).pt",       # Your custom chess model
}

def load_model(model_choice="coco"):
    """Load YOLO model based on dropdown selection."""
    model_path = MODEL_PATHS.get(model_choice, MODEL_PATHS["coco"])
    print(f"[DEBUG] Loading model '{model_choice}' from {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[ERROR] Model path does not exist: {model_path}")

    return YOLO(model_path)

def process_video(video_path, result_folder="static/results", model_choice="coco"):
    """Process video using YOLO model of user's choice."""
    model = load_model(model_choice)

    os.makedirs(result_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"Could not open video: {video_path}")

    filename = os.path.basename(video_path)
    output_path = os.path.join(result_folder, filename)

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    conf_threshold = 0.25
    dist_ratio = 0.06
    max_lost_frames = 15

    dist_threshold = max(width, height) * dist_ratio
    tracked = {}
    frame_idx = 0

    print(f"[DEBUG] Starting video detection using '{model_choice}' model...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        res0 = results[0]
        boxes = getattr(res0, "boxes", None)
        detected_now = []

        if boxes is not None and len(getattr(boxes, "xyxy", [])) > 0:
            try:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
            except Exception:
                xyxy = np.array(boxes.xyxy).astype(float)
                confs = np.array(boxes.conf).astype(float)
                cls_ids = np.array(boxes.cls).astype(int)

            for i, conf in enumerate(confs):
                if conf < conf_threshold:
                    continue
                cname = res0.names[int(cls_ids[i])]
                x1, y1, x2, y2 = xyxy[i]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                detected_now.append((cname, (cx, cy)))

        for cname, centroid in detected_now:
            if cname not in tracked:
                tracked[cname] = []

            matched = False
            best_idx, best_dist = None, None
            for idx, obj in enumerate(tracked[cname]):
                ox, oy = obj['centroid']
                d = math.hypot(centroid[0] - ox, centroid[1] - oy)
                if best_dist is None or d < best_dist:
                    best_dist, best_idx = d, idx

            if best_dist is not None and best_dist <= dist_threshold:
                tracked[cname][best_idx]['centroid'] = centroid
                tracked[cname][best_idx]['last_seen'] = frame_idx
                matched = True

            if not matched:
                tracked[cname].append({'centroid': centroid, 'last_seen': frame_idx})

        for cname in list(tracked.keys()):
            tracked[cname] = [obj for obj in tracked[cname] if (frame_idx - obj['last_seen']) <= max_lost_frames]

        annotated_frame = res0.plot()

        counts_so_far = {c: len(tracked[c]) for c in tracked if len(tracked[c]) > 0}
        y = 25
        for cls, cnt in counts_so_far.items():
            cv2.putText(annotated_frame, f"{cls}: {cnt}", (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y += 22

        out.write(annotated_frame)
        frame_idx += 1

    cap.release()
    out.release()

    counts = {c: len(objs) for c, objs in tracked.items()}
    print(f"[DEBUG] Finished processing '{video_path}' with {len(counts)} unique detections.")
    return output_path, counts
