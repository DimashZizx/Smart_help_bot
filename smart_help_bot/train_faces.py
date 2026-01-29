import cv2
import os
import json
import numpy as np

BASE_DIR = os.path.join("data", "faces")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "lbph_model.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

images = []
labels = []
label_map = {}
current_id = 0

for person_name in os.listdir(BASE_DIR):
    person_dir = os.path.join(BASE_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue

    label_map[person_name] = current_id
    for file in os.listdir(person_dir):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(person_dir, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(img)
            labels.append(current_id)

    current_id += 1

if len(images) < 10:
    raise RuntimeError("Слишком мало фото для обучения")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(images, np.array(labels))
recognizer.save(MODEL_PATH)

id_to_name = {v: k for k, v in label_map.items()}
with open(LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(id_to_name, f, ensure_ascii=False, indent=2)

print("✅ Обучение завершено")
print("Модель:", MODEL_PATH)
print("Лейблы:", id_to_name)
