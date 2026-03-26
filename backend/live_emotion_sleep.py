import cv2
import mediapipe as mp
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import base64, io

app = Flask(__name__)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

def eyes_closed_ratio(landmarks, image_width, image_height):
    # Landmarks for left and right eyes
    left_eye = [33, 133]   # approximate indices
    right_eye = [362, 263]

    def vertical_ratio(points):
        y_top = landmarks[points[0]].y * image_height
        y_bottom = landmarks[points[1]].y * image_height
        return abs(y_top - y_bottom)

    left = vertical_ratio(left_eye)
    right = vertical_ratio(right_eye)

    avg = (left + right) / 2
    return avg

@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    img_b64 = data['image'].split(",")[1] if "data:" in data['image'] else data['image']
    img_bytes = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    cv_img = np.array(img)
    results = face_mesh.process(cv_img)
    sleepy = False

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        ratio = eyes_closed_ratio(landmarks, cv_img.shape[1], cv_img.shape[0])
        # Threshold: adjust experimentally
        sleepy = ratio < 5  # very small number → eyes likely closed

    return jsonify({"sleepy": sleepy})

if __name__ == "__main__":
    app.run(debug=True)
