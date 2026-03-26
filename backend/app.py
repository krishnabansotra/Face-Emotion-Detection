from flask import Flask, request, jsonify, send_from_directory
import os, io, base64, sys
from PIL import Image
import numpy as np
import cv2

# Try to import Keras if available
try:
    from tensorflow.keras.models import load_model
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "emotion_model.h5")

EMOTIONS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Load Haar Cascades for face, eyes, and smile detection
face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
smile_cascade_path = cv2.data.haarcascades + "haarcascade_smile.xml"

face_cascade = cv2.CascadeClassifier(face_cascade_path)
eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
smile_cascade = cv2.CascadeClassifier(smile_cascade_path)

model = None
if KERAS_AVAILABLE and os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        print("Loaded Keras model successfully.")
    except Exception as e:
        print("Failed to load model:", e, file=sys.stderr)
else:
    if not KERAS_AVAILABLE:
        print("TensorFlow/Keras not installed. Using feature-based fallback predictor.")
    else:
        print("No model file found. Using feature-based fallback predictor.")

def preprocess_face(img, target_size=(48,48)):
    img = img.convert('L').resize(target_size)
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1, target_size[0], target_size[1], 1)
    return arr

def fallback_predict(img):
    cv_img = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # 1. Smile detection
    smiles = smile_cascade.detectMultiScale(gray, scaleFactor=1.7, minNeighbors=20)
    if len(smiles) > 0:
        return 'Happy'

    # 2. Eye detection - closed/squinted eyes can indicate distress or anger
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10)
    avg_brightness = np.array(img.convert('L')).mean()

    if len(eyes) < 2:
        if avg_brightness < 90:
            return 'Angry'
        else:
            return 'Sad'
    
    # default based on overall tone
    if avg_brightness < 120:
        return 'Neutral'
    else:
        return 'Surprise'

@app.route("/")
def index():
    return send_from_directory(os.path.join(os.path.dirname(__file__), "..", "frontend"), "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"error": "No image provided"}), 400
    img_b64 = data['image']
    if img_b64.startswith("data:"):
        img_b64 = img_b64.split(",",1)[1]

    try:
        img_bytes = base64.b64decode(img_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    except Exception as e:
        return jsonify({"error":"Invalid image","detail":str(e)}), 400

    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

    if len(faces) == 0:
        return jsonify({"error": "No face detected"}), 200

    # largest face
    faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
    x, y, w, h = faces[0]
    face_crop = img.crop((x, y, x+w, y+h))

    if model:
        try:
            inp = preprocess_face(face_crop)
            preds = model.predict(inp)
            idx = int(np.argmax(preds))
            emotion = EMOTIONS[idx]
        except Exception:
            emotion = fallback_predict(face_crop)
    else:
        emotion = fallback_predict(face_crop)

    return jsonify({"emotion": emotion, "box": [int(x),int(y),int(w),int(h)]})

@app.route("/frontend/<path:filename>")
def frontend_files(filename):
    return send_from_directory(os.path.join(os.path.dirname(__file__), "..", "frontend"), filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
