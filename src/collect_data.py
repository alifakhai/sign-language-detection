import cv2
import numpy as np
import os
from cvzone.HandTrackingModule import HandDetector
from cvzone.FaceDetectionModule import FaceDetector

DATASET_SIZE = 200
GESTURES = ["A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z"]
DATA_PATH = "data/my_dataset"

for gesture in GESTURES:
    os.makedirs(os.path.join(DATA_PATH, gesture), exist_ok=True)

cap = cv2.VideoCapture(0)
hand_detector = HandDetector(detectionCon=0.8, maxHands=2)
face_detector = FaceDetector(minDetectionCon=0.8)

for gesture in GESTURES:
    print(f"Collecting data for: {gesture}")
    print(f"Press SPACE to start collecting")
    
    counter = 0
    collecting = False
    
    while counter < DATASET_SIZE:
        success, frame = cap.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        hands, frame = hand_detector.findHands(frame, flipType=False)
        frame, bboxs = face_detector.findFaces(frame)
        
        cv2.putText(frame, f"Gesture: {gesture} [{counter}/{DATASET_SIZE}]", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        if not collecting:
            cv2.putText(frame, "Press SPACE to start",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
        cv2.imshow("Collect Data", frame)
        
        key = cv2.waitKey(1)
        if key == ord(' ') and not collecting:
            collecting = True
            
        if collecting and hands:
            img_path = os.path.join(DATA_PATH, gesture, f"{counter}.jpg")
            cv2.imwrite(img_path, frame)
            counter += 1
            
    if key == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()