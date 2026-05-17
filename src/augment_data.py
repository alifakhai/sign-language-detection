import cv2
import os
import numpy as np
from albumentations import (
    Compose, RandomBrightnessContrast, HorizontalFlip,
    ShiftScaleRotate, GaussNoise, Blur
)

DATA_PATH = "data/Citra BISINDO"
AUGMENT_PER_IMAGE = 15

transform = Compose([
    RandomBrightnessContrast(p=0.5),
    ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.7),
    GaussNoise(p=0.3),
    Blur(blur_limit=3, p=0.2),
])

print("Augmenting dataset...")

for gesture in os.listdir(DATA_PATH):
    folder = os.path.join(DATA_PATH, gesture)
    if not os.path.isdir(folder):
        continue
    
    images = [f for f in os.listdir(folder) if f.endswith('.jpg') or f.endswith('.png')]
    
    for img_file in images:
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        for i in range(AUGMENT_PER_IMAGE):
            augmented = transform(image=img)['image']
            save_path = os.path.join(folder, f"aug_{img_file}_{i}.jpg")
            cv2.imwrite(save_path, augmented)
    
    print(f"Done: {gesture}")

print("Augmentation complete!")