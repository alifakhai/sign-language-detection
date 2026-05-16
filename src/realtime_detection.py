import cv2
import numpy as np
import pickle
from cvzone.HandTrackingModule import HandDetector
from cvzone.FaceDetectionModule import FaceDetector

with open("model/gesture_model.pkl", "rb") as f:
    model = pickle.load(f)
    
with open("model/gesture_labels.pkl", "rb") as f:
    gestures = pickle.load(f)
    
cap = cv2.VideoCapture(0)
hand_detector = HandDetector(detectionCon=0.8, maxHands=2)
face_detector = FaceDetector(minDetectionCon=0.8)

while True:
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    hands, frame = hand_detector.findHands(frame, flipType=False)
    frae, bboxs = face_detector.findFaces(frame)
    
    if hands:
        hand = hands[0]
        landmarks = np.array(hand["lmList"]).flatten()
        prediction = model.predict([landmarks])[0]
        confidence = model.predict_proba([landmarks])[0].max() * 100
        gesture_name = gestures[prediction]
        
        cv2.putText(frame, f"Gesture: {gesture_name}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {confidence:.1f}%",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
    else:
        cv2.putText(frame, "No hand detected",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    cv2.imshow("Real-Time Gesture Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord ('q'):
        break
    
cap.release()
cv2.destroyAllWindows()
