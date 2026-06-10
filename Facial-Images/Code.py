import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.85,  # Even higher for reliability
    min_tracking_confidence=0.85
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
            try:
                left_eye = face_landmarks.landmark[33]
                right_eye = face_landmarks.landmark[263]
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]
                h, w, _ = frame.shape

                # Draw mesh for the whole face (optional: use FACEMESH_CONTOURS for outline only)
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(thickness=1, color=(0,255,0))
                )

                # Overlay cartoon glasses
                left_eye_xy = (int(left_eye.x * w), int(left_eye.y * h))
                right_eye_xy = (int(right_eye.x * w), int(right_eye.y * h))
                eye_radius = int(0.5 * np.linalg.norm(np.array(left_eye_xy) - np.array(right_eye_xy)))
                cv2.circle(frame, left_eye_xy, eye_radius // 3, (255, 0, 0), 2)
                cv2.circle(frame, right_eye_xy, eye_radius // 3, (255, 0, 0), 2)
                cv2.line(frame, left_eye_xy, right_eye_xy, (255, 0, 0), 2)

                # Overlay animated mouth
                upper_lip_xy = (int(upper_lip.x * w), int(upper_lip.y * h))
                lower_lip_xy = (int(lower_lip.x * w), int(lower_lip.y * h))
                cv2.ellipse(frame, ((upper_lip_xy[0] + lower_lip_xy[0]) // 2, (upper_lip_xy[1] + lower_lip_xy[1]) // 2),
                            (eye_radius // 4, eye_radius // 8), 0, 0, 180, (0, 0, 255), 2)
            except Exception as e:
                # Skip overlays if landmarks aren't found/stable
                pass

    cv2.imshow('Improved Avatar Animation', frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
