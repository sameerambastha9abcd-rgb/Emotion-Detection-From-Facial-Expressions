import cv2
import numpy as np
import threading
from tensorflow.keras.models import load_model

model = load_model("emotiondetector.h5")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
          4: 'neutral', 5: 'sad', 6: 'surprise'}

last_label = ""
busy = False

def predict_async(face_img):
    global last_label, busy
    try:
        img = face_img.reshape(1, 48, 48, 1) / 255.0
        pred = model(img, training=False).numpy()
        last_label = labels[int(pred.argmax())]
    finally:
        busy = False

webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not webcam.isOpened():
    raise RuntimeError("Webcam nahi khul raha. Camera permission check karo.")

frame_count = 0
faces = []

while True:
    ret, im = webcam.read()
    if not ret:
        break
    frame_count += 1
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # face detection har 3rd frame par, chhoti image par (tez)
    if frame_count % 3 == 0:
        small = cv2.resize(gray, (320, 240))
        detected = face_cascade.detectMultiScale(small, 1.2, 5, minSize=(40, 40))
        faces = [(x * 2, y * 2, w * 2, h * 2) for (x, y, w, h) in detected]

    for (p, q, r, s) in faces:
        cv2.rectangle(im, (p, q), (p + r, q + s), (255, 0, 0), 2)
        if not busy:
            busy = True
            face = cv2.resize(gray[q:q + s, p:p + r], (48, 48))
            threading.Thread(target=predict_async, args=(face,), daemon=True).start()
        cv2.putText(im, last_label, (p - 10, q - 10),
                    cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, (0, 0, 255))

    cv2.imshow("Output", im)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

webcam.release()
cv2.destroyAllWindows()