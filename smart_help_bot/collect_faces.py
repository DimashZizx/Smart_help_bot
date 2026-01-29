import cv2
import os
import time

PERSON_NAME = "name1" #После создание снимков перевести на name2 
SAVE_DIR = os.path.join("data", "faces", PERSON_NAME)
os.makedirs(SAVE_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Камера не открылась. Попробуй поменять VideoCapture(0) на (1).")

print("Нажимай 's' чтобы сохранить лицо, 'q' чтобы выйти.")

count = 0
last_save = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Не удалось прочитать кадр.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 2)

    cv2.putText(frame, f"{PERSON_NAME} saved: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Collect Faces", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    if key == ord("s") and len(faces) > 0:
        now = time.time()
        if now - last_save < 0.3:
            continue
        last_save = now

        (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        filename = os.path.join(SAVE_DIR, f"{PERSON_NAME}_{count:03d}.png")
        cv2.imwrite(filename, face_img)
        count += 1
        print("Saved:", filename)

cap.release()
cv2.destroyAllWindows()
