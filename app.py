#app.py
from flask import Flask, render_template, request, jsonify, Response
import os
import uuid
from detect_image import process_image
from detect_video import process_video
from yolo_webcam import generate_frames

app = Flask(__name__)

# Folders for uploads and results
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# In-memory history (clears when server restarts)
history = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    model_choice = request.form.get('model', 'coco')  # Default to coco if not selected

    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    unique_name = f"{uuid.uuid4()}{ext}"
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(upload_path)


    # Process file with YOLO
    if ext in ['.jpg', '.jpeg', '.png']:
        output_path, counts = process_image(upload_path, result_folder=app.config['RESULT_FOLDER'], model_choice=model_choice)
    elif ext in ['.mp4', '.avi', '.mov']:
        model_choice = request.form.get("dataset", "coco")
        output_path, counts = process_video(upload_path, result_folder=app.config['RESULT_FOLDER'], model_choice=model_choice)

    else:
        return jsonify({"error": "Unsupported file type"}), 400

    result_info = {
        "message": f"Detection complete using {model_choice.upper()} model",
        "upload_url": f"/static/uploads/{unique_name}",
        "result_url": f"/static/results/{os.path.basename(output_path)}",
        "counts": counts
    }

    # Save to history
    history.append(result_info)

    return jsonify(result_info)

@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(history)

@app.route('/webcam/live')
def webcam_live():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
