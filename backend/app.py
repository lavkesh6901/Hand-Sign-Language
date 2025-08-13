from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import time
import mediapipe as mp
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)
CORS(app)

# Load model and labels
try:
    model_path = os.path.join(os.path.dirname(__file__), "models", "landmark_model.keras")
    model = load_model(model_path)
    labels_path = os.path.join(os.path.dirname(__file__), "models", "labels.txt")
    with open(labels_path, "r") as f:
        labels = [line.strip().split(maxsplit=1)[1] for line in f]
    print("[INFO] Model and labels loaded successfully.")
except Exception as e:
    print(f"[ERROR] Failed to load model or labels: {e}")
    model = None
    labels = []

# ✅ MediaPipe Hands setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        image_file = request.files['image']
        npimg = np.frombuffer(image_file.read(), np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 🛠 Delay to avoid MediaPipe packet mismatch
        time.sleep(0.01)

        results = hands.process(imgRGB)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmark_data = []
            for lm in hand_landmarks.landmark:
                landmark_data.extend([lm.x, lm.y])

            prediction = model.predict(np.array([landmark_data]))
            label_index = np.argmax(prediction)
            confidence = float(np.max(prediction))
            label = labels[label_index]

            return jsonify({'prediction': label, 'confidence': confidence})

        return jsonify({'prediction': 'No hand detected', 'confidence': 0.0})
    
    except Exception as e:
        print("Error:", str(e))
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
