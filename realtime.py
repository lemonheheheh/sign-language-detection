import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# ---------------- PARTICLES ----------------
particles = []
FINGERTIPS = [4, 8, 12, 16, 20]

class Particle:
    def __init__(self, x, y):
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([
            np.random.randn() * 1.5,
            -np.random.rand() * 2.5  # float upward
        ])
        self.life = np.random.randint(10, 25)

        colors = [
            (255, 100, 255),
            (100, 255, 255),
            (255, 255, 100),
            (255, 150, 50),
        ]
        self.color = colors[np.random.randint(0, len(colors))]

def spawn_sparkles(x, y, frame):
    img_x = int(x * frame.shape[1])
    img_y = int(y * frame.shape[0])
    for _ in range(40):
        particles.append(Particle(img_x, img_y))

def spawn_trail_particles(results, image):
    h, w, _ = image.shape

    # RIGHT HAND
    if results.right_hand_landmarks:
        for idx in FINGERTIPS:
            lm = results.right_hand_landmarks.landmark[idx]
            x = int(lm.x * w)
            y = int(lm.y * h)

            for _ in range(4):
                particles.append(Particle(x, y))

    # LEFT HAND
    if results.left_hand_landmarks:
        for idx in FINGERTIPS:
            lm = results.left_hand_landmarks.landmark[idx]
            x = int(lm.x * w)
            y = int(lm.y * h)

            for _ in range(4):
                particles.append(Particle(x, y))

# ---------------- MODEL ----------------
actions = np.array([
    'help', 'see you later', 'i love you',
    'absolute cinema', '67', 'please', 'jojo', 'magic', 'hello', 'horse'
])

model = load_model('sign_model.h5')
sequence_length = 30
threshold = 0.8

# ---------------- MEDIAPIPE ----------------
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model_mp):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model_mp.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility]
                     for res in results.pose_landmarks.landmark]).flatten() \
                     if results.pose_landmarks else np.zeros(33*4)

    lh = np.array([[res.x, res.y, res.z]
                   for res in results.left_hand_landmarks.landmark]).flatten() \
                   if results.left_hand_landmarks else np.zeros(21*3)

    rh = np.array([[res.x, res.y, res.z]
                   for res in results.right_hand_landmarks.landmark]).flatten() \
                   if results.right_hand_landmarks else np.zeros(21*3)

    return np.concatenate([pose, lh, rh])

# ---------------- PREPROCESSING (MATCH TRAINING) ----------------
def make_relative(keypoints):
    pose = keypoints[:33*4]
    lh = keypoints[33*4:33*4 + 21*3]
    rh = keypoints[33*4 + 21*3:]

    lh = lh.reshape(21, 3)
    rh = rh.reshape(21, 3)

    if np.any(lh):
        lh = lh - lh[0]
    if np.any(rh):
        rh = rh - rh[0]

    return np.concatenate([pose, lh.flatten(), rh.flatten()])

def normalize_sequence(sequence):
    sequence = np.array(sequence)
    mean = np.mean(sequence)
    std = np.std(sequence) + 1e-6
    return (sequence - mean) / std

# ---------------- MAIN ----------------
sequence = []
sentence = []
predictions = []
last_action = None

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image, results = mediapipe_detection(frame, holistic)

        # Draw landmarks
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # -------- PREPROCESS --------
        keypoints = extract_keypoints(results)
        keypoints = make_relative(keypoints)

        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        detected_action = "NONE"

        # -------- PREDICTION --------
        if len(sequence) == sequence_length:
            input_seq = normalize_sequence(sequence)

            res = model.predict(np.expand_dims(input_seq, axis=0), verbose=0)[0]
            pred_class = np.argmax(res)
            confidence = res[pred_class]

            predictions.append(pred_class)

            if len(predictions) >= 10:
                last_preds = predictions[-10:]
                most_common = np.bincount(last_preds).argmax()
                consistency = np.mean(np.array(last_preds) == most_common)

                if (
                    confidence > threshold and
                    most_common == pred_class and
                    consistency > 0.8
                ):
                    detected_action = actions[pred_class]
                    sentence = [detected_action]
                else:
                    sentence = ["NONE"]

        # -------- MAGIC EFFECTS --------
        if detected_action == "magic":
            spawn_trail_particles(results, image)

            if last_action != "magic":
                # RIGHT HAND BURST
                if results.right_hand_landmarks:
                    x = np.mean([lm.x for lm in results.right_hand_landmarks.landmark])
                    y = np.mean([lm.y for lm in results.right_hand_landmarks.landmark])
                    spawn_sparkles(x, y, image)

                # LEFT HAND BURST
                if results.left_hand_landmarks:
                    x = np.mean([lm.x for lm in results.left_hand_landmarks.landmark])
                    y = np.mean([lm.y for lm in results.left_hand_landmarks.landmark])
                    spawn_sparkles(x, y, image)

        last_action = detected_action

        overlay = image.copy()

        for p in particles:
            p.pos += p.vel
            p.life -= 1

            alpha = p.life / 25
            size = max(2, int(6 * alpha))

            # main particle
            cv2.circle(image, tuple(p.pos.astype(int)), size, p.color, -1)

            # glow
            cv2.circle(overlay, tuple(p.pos.astype(int)), size * 3, p.color, -1)

        image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)

        particles[:] = [p for p in particles if p.life > 0]

        # -------- UI --------
        cv2.rectangle(image, (0, 0), (1000, 40), (245, 117, 16), -1)
        cv2.putText(
            image,
            ' '.join(sentence),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.imshow('Sign Detection', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()