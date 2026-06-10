import tensorflow as tf
print("TensorFlow version:", tf.__version__)

import keras
print("Keras version:", keras.__version__)

import numpy as np
print("NumPy version:", np.__version__)

import cv2
from deepface import DeepFace

# Map emotions to emoji image filenames
EMOJI_PATHS = {
    "angry": "angry.png",
    "disgust": "disgust.png",
    "fear": "fear.png",
    "happy": "happy.png",
    "sad": "sad.png",
    "surprise": "surprise.png",
    "neutral": "neutral.png"
}

def overlay_emoji(frame, emoji_img, x, y, w, h):
    emoji_img = cv2.resize(emoji_img, (w, h))
    if emoji_img.shape[2] == 4:  # PNG with alpha channel
        alpha_emoji = emoji_img[:, :, 3] / 255.0
        for c in range(3):
            frame[y:y+h, x:x+w, c] = (emoji_img[:, :, c] * alpha_emoji +
                                      frame[y:y+h, x:x+w, c] * (1 - alpha_emoji))
    else:  # JPG or PNG without alpha
        frame[y:y+h, x:x+w] = emoji_img
    return frame

# Preload emojis
loaded_emojis = {}
for emo, path in EMOJI_PATHS.items():
    try:
        loaded_emojis[emo] = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    except:
        loaded_emojis[emo] = None

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        faces = result if isinstance(result, list) else [result]
        for face in faces:
            x, y, w, h = face['region']['x'], face['region']['y'], face['region']['w'], face['region']['h']
            emotions = face['emotion']
            dominant = face['dominant_emotion']
            # Draw all scores
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Dominant: {dominant}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y_offset = y + h + 20
            for emo, score in emotions.items():
                cv2.putText(frame, f"{emo}: {score:.2f}", (x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                y_offset += 15
            # Overlay emoji for dominant emotion if image exists
            emoji_img = loaded_emojis.get(dominant)
            if emoji_img is not None:
                frame = overlay_emoji(frame, emoji_img, x, y, w, h)
    except Exception as e:
        cv2.putText(frame, 'No face detected', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow('Real-time Emotion Recognition', frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
