import cv2
import mediapipe as mp
import math

# ---------- Helper Function ----------
def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

# ---------- MediaPipe Setup ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# ---------- Webcam ----------
cap = cv2.VideoCapture(0)

def calculate_angle(a, b, c):
    # Angle at point b
    angle = math.degrees(
        math.atan2(c.y - b.y, c.x - b.x) -
        math.atan2(a.y - b.y, a.x - b.x)
    )
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return angle

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    total_fingers = 0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            lm = hand_landmarks.landmark

            # Each finger uses 3 points
            fingers = [
                (5, 6, 8),     # Index
                (9,10,12),     # Middle
                (13,14,16),    # Ring
                (17,18,20)     # Pinky
            ]

            for mcp, pip, tip in fingers:
                angle = calculate_angle(lm[mcp], lm[pip], lm[tip])
                if angle > 160:   # Straight finger threshold
                    total_fingers += 1

            # Thumb (special angle)
            thumb_angle = calculate_angle(lm[1], lm[2], lm[4])
            if thumb_angle > 150:
                total_fingers += 1

    # Display count
    cv2.putText(frame, f'Fingers: {total_fingers}',
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3)

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()