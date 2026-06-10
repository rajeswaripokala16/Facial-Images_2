import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# Load YOLOv8 object detection model
model_obj = YOLO("yolov8n.pt")  # nano for speed

# Load emotion recognition model
emotion_model = load_model("emotion_model.h5")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# OpenCV face detector (Haar cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ----------- OBJECT DETECTION (YOLOv8) -----------
    results = model_obj(frame, verbose=False)
    annotated_frame = results[0].plot()

    # ----------- FACE & EMOTION DETECTION -----------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float") / 255.0
        roi_gray = np.expand_dims(np.expand_dims(roi_gray, -1), 0)
        preds = emotion_model.predict(roi_gray)
        emotion = emotion_labels[np.argmax(preds)]
        cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(annotated_frame, emotion, (x, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

    # ---------------- DISPLAY -----------------
    cv2.imshow("Object + Emotion Detection", annotated_frame)
    if cv2.waitKey(1) in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()
