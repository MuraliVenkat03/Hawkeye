# from ultralytics import YOLO
# import cv2
# import os
# from collections import Counter
#
# MODEL_PATHS = {
#     "coco": "../Yolo-Weights/yolov8s.pt",
#     "chess": "../Yolo-Weights/best (1).pt",
# }
#
# def load_model(model_choice="coco"):
#     model_path = MODEL_PATHS.get(model_choice, MODEL_PATHS["coco"])
#     return YOLO(model_path)
#
# def generate_frames(result_folder="static/results", model_choice="coco"):
#
#     model = load_model(model_choice)
#
#     os.makedirs(result_folder, exist_ok=True)
#     output_path = os.path.join(result_folder, "webcam_output.mp4")
#
#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         raise Exception("Could not open webcam")
#
#     fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#
#     fourcc = cv2.VideoWriter_fourcc(*'avc1')
#     out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
#
#     # ✅ Keep full detection counts
#     total_counts = Counter()
#
#     while True:
#         success, frame = cap.read()
#         if not success:
#             break
#
#         results = model(frame)
#         res0 = results[0]
#
#         # ✅ Count detections for this frame
#         class_ids = res0.boxes.cls.cpu().numpy().astype(int).tolist()
#         class_names = [res0.names[cid] for cid in class_ids]
#         total_counts.update(class_names)
#
#         annotated_frame = res0.plot()
#         out.write(annotated_frame)
#
#         cv2.imshow("Webcam Detection", annotated_frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#
#     cap.release()
#     out.release()
#     cv2.destroyAllWindows()
#
#     return output_path, dict(total_counts)
from ultralytics import YOLO
import cv2
from collections import Counter

model = YOLO("../Yolo-Weights/yolov8s.pt")  # You can change to yolov8s.pt, yolov8m.pt etc.

def generate_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    while True:
        success, frame = cap.read()
        if not success:
            break

        # YOLO detection
        results = model(frame)
        annotated_frame = results[0].plot()

        # Count detections
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int).tolist()
        class_names = [results[0].names[cid] for cid in class_ids]
        counts = dict(Counter(class_names))

        # Overlay counts on the frame
        y = 30
        for cls, cnt in counts.items():
            cv2.putText(annotated_frame, f"{cls}: {cnt}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y += 25

        # Encode to JPEG for streaming
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
