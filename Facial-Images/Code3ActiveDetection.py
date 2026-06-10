import cv2
import mediapipe as mp
import numpy as np
import time
import csv

# Advanced 6-point eye landmarks
LEFT_EYE_IDX = [33, 159, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 386, 385, 263, 380, 373]
NOSE_TIP = 1

# Calibration parameters
EYE_AR_THRESH = 0.19   # Try 0.19-0.21, print EAR to tune for your face
BLINK_CLOSE_SEC = 0.15 # Closure above this == blink
LONG_CLOSE_SEC = 1.2   # Closure above this == drowsy

SCORE_PENALTY_NO_FACE = 10
SCORE_PENALTY_DROWSY = 12
SCORE_PENALTY_GAZE = 5
SCORE_PENALTY_IDLE = 5

def euclidean(pt1, pt2):
    return np.sqrt((pt1.x - pt2.x) ** 2 + (pt1.y - pt2.y) ** 2)

def EAR(eye):
    # eye: list of 6 landmarks
    vertical1 = euclidean(eye[1], eye[5])
    vertical2 = euclidean(eye[2], eye[4])
    horizontal = euclidean(eye[0], eye[3])
    return (vertical1 + vertical2) / (2.0 * horizontal)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

def get_gaze(face_landmarks):
    nose = face_landmarks.landmark[NOSE_TIP]
    if nose.x < 0.32: gaze_x = "Left"
    elif nose.x > 0.68: gaze_x = "Right"
    else: gaze_x = "Center"
    if nose.y < 0.35: gaze_y = "Up"
    elif nose.y > 0.65: gaze_y = "Down"
    else: gaze_y = "Center"
    if gaze_y == "Center": return gaze_x
    elif gaze_x == "Center": return gaze_y
    else: return f"{gaze_y}-{gaze_x}"

def draw_info(frame, texts, start_pt=(10,40)):
    for idx, (txt, col) in enumerate(texts):
        y = start_pt[1] + idx * 28
        cv2.putText(frame, txt, (start_pt[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2, cv2.LINE_AA)

blink_counter = 0
long_blink_counter = 0
eye_closed_start = None
gaze = "Center"
blink_status = "Eyes Open"
status = "FOCUSED"
inactivity_warning = ""
no_face_warn = ""
head_idle_warn = ""
concentration_score = 100
total_distracted = 0
total_focused = 0
last_face_time = time.time()
last_move_time = time.time()
last_nose_pos = None

session_log = []
session_start = time.time()
frame_interval = 0.08 # ~12 FPS for good blink detection

cap = cv2.VideoCapture(0)

while True:
    loop_start = time.time()
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w = frame.shape[:2]
    t_now = time.time()
    elapsed = int(t_now - session_start)
    session_min, session_sec = divmod(elapsed, 60)
    detected = False
    drowsy_flag = False
    move_flag = False

    inactivity_warning = ""
    no_face_warn = ""
    head_idle_warn = ""

    avg_ear = 0.0

    # Main detection
    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        detected = True
        last_face_time = t_now
        mp_drawing.draw_landmarks(
            frame, face_landmarks, mp_face_mesh.FACEMESH_TESSELATION, 
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(thickness=1, color=(0,200,0))
        )

        # EAR computation (for both eyes)
        left_eye = [face_landmarks.landmark[i] for i in LEFT_EYE_IDX]
        right_eye = [face_landmarks.landmark[i] for i in RIGHT_EYE_IDX]
        left_ear = EAR(left_eye)
        right_ear = EAR(right_eye)
        avg_ear = (left_ear + right_ear) / 2

        if avg_ear < EYE_AR_THRESH:
            if blink_status in ["Eyes Open", "No Face"]:
                blink_status = "Eyes Closed"
                eye_closed_start = t_now
            elif eye_closed_start:
                closed_time = t_now - eye_closed_start
                if closed_time > LONG_CLOSE_SEC:
                    if blink_status != "DROWSY":
                        long_blink_counter += 1
                    blink_status = "DROWSY"
                    drowsy_flag = True
                    if concentration_score > SCORE_PENALTY_DROWSY:
                        concentration_score -= SCORE_PENALTY_DROWSY
                elif closed_time > BLINK_CLOSE_SEC and blink_status != "BLINK":
                    blink_counter += 1
                    blink_status = "BLINK"
                    eye_closed_start = None
        else:
            blink_status = "Eyes Open"
            eye_closed_start = None

        # Gaze
        prev_gaze = gaze
        gaze = get_gaze(face_landmarks)
        if gaze not in ["Center", "Up", "Down"]:
            if prev_gaze != gaze and concentration_score > SCORE_PENALTY_GAZE:
                concentration_score -= SCORE_PENALTY_GAZE

        # Clamp and update status
        if concentration_score < 20 or drowsy_flag:
            status = "DISTRACTED"
            total_distracted += frame_interval
        else:
            status = "FOCUSED"
            total_focused += frame_interval

    else:
        blink_status = "No Face"
        status = "DISTRACTED"
        no_face_warn = "No face detected. Please face camera."
        if t_now - last_face_time > 5:
            inactivity_warning = "Absent! Face not found for a while."
            if concentration_score > SCORE_PENALTY_NO_FACE:
                concentration_score -= SCORE_PENALTY_NO_FACE
        total_distracted += frame_interval

    concentration_score = max(0, min(100, concentration_score))

    # Info overlay, including EAR for tuning
    session_time = f"Session: {session_min:02d}:{session_sec:02d}"
    texts = [
        (f"Gaze: {gaze}", (240,180,40)),
        (f"Blinks: {blink_counter}", (100,200,255)),
        (f"Long Closes: {long_blink_counter}", (220,120,255)),
        (f"BlinkStatus: {blink_status}", (145,255,135) if blink_status=="Eyes Open" else (100,0,255)),
        (f"EAR: {avg_ear:.3f}", (100,140,220)),
        (f"Concentration: {concentration_score}", (30,255,0)),
        (f"Status: {status}", (0,0,255) if status=="DISTRACTED" else (0,180,255)),
        (session_time, (150,255,255)),
        (f"Focus: {int(total_focused)}s Distr: {int(total_distracted)}s", (210,128,255)),
        (no_face_warn, (0,0,255)),
        (inactivity_warning, (0,0,255))
    ]
    draw_info(frame, [t for t in texts if t[0]], (10, 40))

    session_log.append([
        elapsed, status, round(concentration_score,2), blink_counter, long_blink_counter,
        gaze, blink_status, total_focused, total_distracted, no_face_warn, inactivity_warning, avg_ear
    ])

    cv2.imshow("Blink-Ready Concentration Tracker", frame)
    wait_time = int(max(1, (frame_interval - (time.time()-loop_start))*1000))
    if cv2.waitKey(wait_time) & 0xFF == 27:
        break

# Save session log for analysis
with open("session_log.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "sec", "status", "score", "blinks", "long_blinks", "gaze", "blink_status",
        "focused_sec", "distracted_sec", "no_face_warn", "inactivity", "avg_ear"
    ])
    writer.writerows(session_log)

cap.release()
cv2.destroyAllWindows()
