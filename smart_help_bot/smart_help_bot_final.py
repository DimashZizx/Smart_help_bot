import cv2
import json
import time
import os
import subprocess
import numpy as np

# ================= НАСТРОЙКИ =================

# --- ФРАЗЫ ---
FACE_PHRASES = {
    "dimash": "Name1, қалайсың?",
    "nurislam": "Name2, қалайсың?",
}

QR_PHRASES = {
    "LIB": "Кітапхана",
    "MATH": "Математика кабинеті",
    "CAFE": "Асхана",
}

GREEN_PHRASE = "Жүр"
RED_PHRASE = "Тоқта"

# --- ПОРОГИ ---
FACE_CONF_THRESHOLD = 70
FACE_ABSENT_RESET_SEC = 2.0
FACE_STABLE_FRAMES = 3

SAY_COOLDOWN_SEC = 2.0

# --- GREEN ---
GREEN_LOWER = np.array([35, 60, 60])
GREEN_UPPER = np.array([85, 255, 255])
GREEN_RATIO_TH = 0.08

# --- RED (2 диапазон) ---
RED1_LOWER = np.array([0, 70, 70])
RED1_UPPER = np.array([10, 255, 255])
RED2_LOWER = np.array([170, 70, 70])
RED2_UPPER = np.array([180, 255, 255])
RED_RATIO_TH = 0.08

# --- MODEL PATHS ---
MODEL_PATH = os.path.join("models", "lbph_model.yml")
LABELS_PATH = os.path.join("models", "labels.json")

# ================= TTS (Windows SAPI) =================
def speak(text: str):
    safe_text = text.replace("'", " ")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = 0; "
        f"$s.Speak(\"{safe_text}\");"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

# ================= ЗАГРУЗКА МОДЕЛЕЙ =================
if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
    raise RuntimeError("Не работает модель распознавание. train_faces.py -> to check.")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    id_to_name = json.load(f)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

qr = cv2.QRCodeDetector()

# ================= КАМЕРА =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Камера не открылась")

# ================= STATE =================
last_say_time = 0.0
last_say_text = None

last_face_seen_time = 0.0
current_face_name = None
stable_face_name = None
stable_face_count = 0

last_qr = None
last_qr_time = 0.0

# ================= MAIN LOOP =================
while True:
    ok, frame = cap.read()
    if not ok:
        break

    now = time.time()



    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ========== 1️⃣ COLORS ==========
    green_mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

    red_mask1 = cv2.inRange(hsv, RED1_LOWER, RED1_UPPER)
    red_mask2 = cv2.inRange(hsv, RED2_LOWER, RED2_UPPER)
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    h, w = green_mask.shape[:2]
    green_ratio = cv2.countNonZero(green_mask) / (h * w)
    red_ratio = cv2.countNonZero(red_mask) / (h * w)

    color_phrase = None
    if red_ratio > RED_RATIO_TH:
        color_phrase = RED_PHRASE
    elif green_ratio > GREEN_RATIO_TH:
        color_phrase = GREEN_PHRASE

    # ========== 2️⃣ QR ==========
    qr_data, qr_points, _ = qr.detectAndDecode(frame)
    qr_phrase = None
    if qr_data:
        qr_data = qr_data.strip()
        qr_phrase = QR_PHRASES.get(qr_data)

    # ========== 3️⃣ FACE ==========
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(90, 90)
    )

    face_phrase = None

    if len(faces) == 0:
        if (now - last_face_seen_time) > FACE_ABSENT_RESET_SEC:
            current_face_name = None
            stable_face_name = None
            stable_face_count = 0
    else:
        last_face_seen_time = now
        (x, y, fw, fh) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_img = gray[y:y+fh, x:x+fw]
        face_img = cv2.resize(face_img, (200, 200))

        label_id, conf = recognizer.predict(face_img)
        name = id_to_name.get(str(label_id), "unknown")

        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 255, 255), 2)
        cv2.putText(frame, f"{name} ({conf:.0f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if name in FACE_PHRASES and conf < FACE_CONF_THRESHOLD:
            if name == stable_face_name:
                stable_face_count += 1
            else:
                stable_face_name = name
                stable_face_count = 1

            if stable_face_count >= FACE_STABLE_FRAMES and current_face_name != name:
                current_face_name = name
                face_phrase = FACE_PHRASES[name]
        else:
            stable_face_name = None
            stable_face_count = 0



    final_phrase = color_phrase or qr_phrase or face_phrase

    if final_phrase:
        if (final_phrase != last_say_text) or ((now - last_say_time) > SAY_COOLDOWN_SEC):
            print("SAY:", final_phrase)
            speak(final_phrase)
            last_say_text = final_phrase
            last_say_time = now

    # ========== DISPLAY ==========
    cv2.putText(frame,
                f"Green:{green_ratio:.2f} Red:{red_ratio:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("SMART HELP BOT (FINAL)  |  q = quit", frame)

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
