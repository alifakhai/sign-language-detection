from flask import Flask, Response, render_template, jsonify
import cv2
import numpy as np
import pickle
from cvzone.HandTrackingModule import HandDetector

app = Flask(__name__, template_folder='../templates')

with open("model/gesture_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/gesture_labels.pkl", "rb") as f:
    gestures = pickle.load(f)

current_gesture = ""
current_confidence = 0.0
gesture_history = []

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
hand_detector = HandDetector(detectionCon=0.8, maxHands=1)

def generate_frames():
    global current_gesture, current_confidence, gesture_history
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)
        hands, frame = hand_detector.findHands(frame, flipType=False, draw=True)

        if hands:
            for hand in hands:
                # Gambar landmark titik-titik tangan warna biru soft
                for lm in hand["lmList"]:
                    cx, cy = lm[0], lm[1]
                    cv2.circle(frame, (cx, cy), 5, (220, 160, 80), cv2.FILLED)
                # Kotak satu-satunya, warna biru soft
                x, y, w, h = hand['bbox']
                cv2.rectangle(frame, (x-10, y-10), (x+w+10, y+h+10), (220, 160, 80), 2)
                # Label Left/Right warna biru soft
                hand_type = hand['type']
                cv2.putText(frame, hand_type, (x-10, y-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 160, 80), 2)

            hand = hands[0]
            lm = np.array(hand["lmList"])
            base = lm[0]
            lm_normalized = lm - base
            scale = np.max(np.abs(lm_normalized)) + 1e-6
            lm_normalized = lm_normalized / scale
            landmarks = lm_normalized.flatten()

            prediction = model.predict([landmarks])[0]
            current_confidence = model.predict_proba([landmarks])[0].max() * 100
            current_gesture = gestures[prediction]

            if len(gesture_history) == 0 or gesture_history[-1] != current_gesture:
                if current_confidence > 70:
                    gesture_history.append(current_gesture)
                    if len(gesture_history) > 5:
                        gesture_history.pop(0)
        else:
            current_gesture = ""
            current_confidence = 0.0

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/gesture_data')
def gesture_data():
    return jsonify({
        'gesture': current_gesture,
        'confidence': round(current_confidence, 1),
        'history': gesture_history
    })

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8080)