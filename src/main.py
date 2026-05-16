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
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
hand_detector = HandDetector(detectionCon=0.5, maxHands=1)
face_detector = FaceDetector(minDetectionCon=0.8)

FONT =cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

while True:
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    hands, frame = hand_detector.findHands(frame, flipType=False)
    # frame, bboxs = face_detector.findFaces(frame)
    
    cv2.rectangle(frame, (0,0), (640, 100), BLACK, -1)
    cv2.putText(frame, "Gesture Detection System",
                (10, 40), FONT, 0.8, WHITE, 2)
    cv2.putText(frame, "Multimodal: Hand + Face",
                (10, 75), FONT, 0.6, YELLOW, 1)
    
    if hands:
        hand = hands[0]
        lm = np.array(hand["lmList"])
        base = lm[0]
        landmarks = (lm - base).flatten()
        
        # prediction = model.predict([landmarks])[0]
        # confidence = model.predict_proba([landmarks])[0].max() * 100
        # gesture_name = gestures[prediction]
        
        # cv2.rectangle(frame, (0, 400), (640, 480), BLACK, -1)
        # cv2.putText(frame, f"Gesture: {gesture_name.upper()}",
        # (10, 440), FONT, 1, GREEN, 2)
        # cv2.putText(frame, f"Confidence: {confidence:.1f}%",
        #            (400, 440), FONT, 0.7, YELLOW, 2)
        
    else:
        cv2.rectangle(frame, (0, 400), (640, 480), BLACK, -1)
        cv2.putText(frame, "No hand Detected",
                    (10, 440), FONT, 1, RED, 2)
        
        cv2.putText(frame, "Press Q to quit",
                    (500, 470), FONT, 0.5, WHITE, 1)
        
        cv2.imshow("Gesture Detection System", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()