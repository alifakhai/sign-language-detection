import cv2
import numpy as np
import os
import pickle
from cvzone.HandTrackingModule import HandDetector
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import pandas as pd

# ============================================================
# KONFIGURASI — sesuaikan jika path berbeda
# ============================================================
DATA_PATH       = "data/my_dataset"
MODEL_OUT       = "model/gesture_model.pkl"
LABELS_OUT      = "model/gesture_labels.pkl"
REPORT_OUT      = "hasil_evaluasi.csv"
CONFMAT_OUT     = "confusion_matrix.csv"
# ============================================================

print("=" * 55)
print("  EVALUASI MODEL WOWO-SIGN")
print("=" * 55)

# ------ 1. Load dataset (sama persis seperti train.py) ------
hand_detector = HandDetector(detectionCon=0.8, maxHands=1)
data, labels, gestures = [], [], []

print("\n[1/4] Memuat dataset...")
for idx, gesture in enumerate(sorted(os.listdir(DATA_PATH))):
    folder = os.path.join(DATA_PATH, gesture)
    if not os.path.isdir(folder):
        continue
    gestures.append(gesture)
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        hands, img = hand_detector.findHands(img, draw=False)
        if hands:
            hand  = hands[0]
            lm    = np.array(hand["lmList"])
            base  = lm[0]
            lm_n  = lm - base
            scale = np.max(np.abs(lm_n)) + 1e-6
            lm_n  = lm_n / scale
            data.append(lm_n.flatten())
            labels.append(idx)

print(f"    Total sampel : {len(data)}")
print(f"    Gestur       : {gestures}")

data   = np.array(data)
labels = np.array(labels)

# ------ 2. Split & latih ulang (seed sama = hasil sama) -----
print("\n[2/4] Melatih model (random_state=42, n_estimators=150)...")
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)
model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ------ 3. Prediksi & simpan model --------------------------
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n[3/4] Akurasi: {accuracy * 100:.2f}%")

os.makedirs("model", exist_ok=True)
with open(MODEL_OUT,  "wb") as f: pickle.dump(model,    f)
with open(LABELS_OUT, "wb") as f: pickle.dump(gestures, f)
print(f"    Model disimpan  -> {MODEL_OUT}")
print(f"    Label disimpan  -> {LABELS_OUT}")

# ------ 4. Classification report per huruf ------------------
print("\n[4/4] Membuat laporan evaluasi...")
label_names = [gestures[i] for i in sorted(set(labels))]

report_dict = classification_report(
    y_test, y_pred,
    target_names=label_names,
    output_dict=True
)

rows = []
for huruf in label_names:
    r = report_dict[huruf]
    rows.append({
        "Huruf"    : huruf,
        "Presisi"  : f"{r['precision']*100:.2f}%",
        "Recall"   : f"{r['recall']*100:.2f}%",
        "F1-Score" : f"{r['f1-score']*100:.2f}%",
        "Support"  : int(r['support'])
    })

# Tambah baris rata-rata
wa = report_dict["weighted avg"]
rows.append({
    "Huruf"    : "Rata-rata (weighted)",
    "Presisi"  : f"{wa['precision']*100:.2f}%",
    "Recall"   : f"{wa['recall']*100:.2f}%",
    "F1-Score" : f"{wa['f1-score']*100:.2f}%",
    "Support"  : int(wa['support'])
})

df_report = pd.DataFrame(rows)
df_report.to_csv(REPORT_OUT, index=False)

# ------ 5. Confusion matrix ---------------------------------
cm = confusion_matrix(y_test, y_pred)
df_cm = pd.DataFrame(cm, index=label_names, columns=label_names)
df_cm.to_csv(CONFMAT_OUT)

# ------ 6. Tampilkan di terminal ----------------------------
print("\n" + "=" * 55)
print("  TABEL REKAP HASIL PER HURUF (untuk Tabel 4.1)")
print("=" * 55)
print(df_report.to_string(index=False))
print("=" * 55)
print(f"\nFile tersimpan:")
print(f"  -> {REPORT_OUT}   (buka di Excel)")
print(f"  -> {CONFMAT_OUT}  (buka di Excel)")
print("\nSELESAI! Salin angka di atas ke tabel skripsi kamu.")