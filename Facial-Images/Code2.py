import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw the facial mesh
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(thickness=1, color=(0,255,0))
            )

            # Example: Animate cartoon glasses (between eye landmarks)
            left_eye = face_landmarks.landmark[33]
            right_eye = face_landmarks.landmark[263]
            h, w, _ = frame.shape
            le_xy = (int(left_eye.x * w), int(left_eye.y * h))
            re_xy = (int(right_eye.x * w), int(right_eye.y * h))
            eye_radius = int(0.5 * np.linalg.norm(np.array(le_xy) - np.array(re_xy)))
            # Draw cartoon glasses
            cv2.circle(frame, le_xy, eye_radius // 3, (255, 0, 0), 3)
            cv2.circle(frame, re_xy, eye_radius // 3, (255, 0, 0), 3)
            cv2.line(frame, le_xy, re_xy, (255, 0, 0), 2)

            # Example: Animate mouth (between upper and lower lip)
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            up_xy = (int(upper_lip.x * w), int(upper_lip.y * h))
            low_xy = (int(lower_lip.x * w), int(lower_lip.y * h))
            cv2.ellipse(
                frame,
                ((up_xy[0] + low_xy[0]) // 2, (up_xy[1] + low_xy[1]) // 2),
                (eye_radius // 4, eye_radius // 8),
                0, 0, 180,
                (0, 0, 255), 2
            )

    cv2.imshow('Real-time Face Mesh & Avatar Animation', frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
