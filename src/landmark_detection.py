import cv2
import mediapipe as mp
from cvzone.HandTrackingModule import HandDetector
from cvzone.FaceDetectionModule import FaceDetector

cap = cv2.VideoCapture(0)
hand_detector = HandDetector(detectionCon=0.8, maxHands=2)
face_detector = FaceDetector(minDetectionCon=0.8)

while True:
    success, frame = cap.read()
    if not success:
        break
    
    frame = cv2.flip(frame, 1)
    
    hands, frame = hand_detector.findHands(frame, flipType=False)
    frame, bboxs = face_detector.findFaces(frame)
    
    cv2.imshow("Landmark Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()