import cv2
import sys

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera cannot be opened")
    sys.exit()
    
while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Error: Cannot read frame")
        break
    
    frame = cv2.flip(frame, 1)
    
    cv2.imshow("Camera Test", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()