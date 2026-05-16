import cv2
import numpy as np
import os
from cvzone.HandTrackingModule import HandDetector
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

GESTURES = ["halo", "tolong", "terima_kasih", "maaf", "tidak_mengerti"]
DATA_PATH = "data"

hand_detector = HandDetector(detectionCon=0.8, maxHands=2)

data = []
labels = []

print("Extracting landmarks from dataset...")

for idx, gesture in enumerate(GESTURES):
    folder = os.path.join(DATA_PATH, gesture)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        hands, img = hand_detector.findHands(img, draw=False)
        
        if hands:
            hand = hands[0]
            lm = np.array(hand["lmList"])
            base = lm[0]
            lm_normalized = (lm - base).flatten()
            landmarks = lm_normalized
            data.append(landmarks)
            labels.append(idx)

print(f"Total samples collected: {len(data)}")

data = np.array(data)
labels = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")

with open("model/gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)
    
with open("model/gesture_labels.pkl", "wb") as f:
    pickle.dump(GESTURES, f)
    
print("Model saved succesfully!")