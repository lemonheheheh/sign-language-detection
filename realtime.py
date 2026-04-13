import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import time
import pygame
pygame.mixer.init()
sound_naruto = pygame.mixer.Sound('sound_naruto.wav')
sound_jojo = pygame.mixer.Sound('sound_jojo.wav')

# ---------------- PARTICLES ----------------
particles = []
FINGERTIPS = [4, 8, 12, 16, 20]

class Particle:
    def __init__(self, x, y):
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.array([
            np.random.randn() * 1.5,
            -np.random.rand() * 2.5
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
    if results.right_hand_landmarks:
        for idx in FINGERTIPS:
            lm = results.right_hand_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            for _ in range(4):
                particles.append(Particle(x, y))
    if results.left_hand_landmarks:
        for idx in FINGERTIPS:
            lm = results.left_hand_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            for _ in range(4):
                particles.append(Particle(x, y))


# ---------------- CLONE SYSTEM ----------------
clones_active = False
clone_start_time = 0
clone_duration = 5

bw_active = False
bw_start_time = 0
bw_duration = 3

clone_offsets = [
    (-250, 0, 0.9), (250, 0, 0.85),
    (-150, -80, 0.8), (150, -80, 0.75),
    (-300, 120, 0.7), (300, 120, 0.65),
    (0, -150, 0.6), (0, 150, 0.55)
]  # (dx, dy, scale)

# selfie segmentation to cut out just the person
mp_selfie = mp.solutions.selfie_segmentation
segmentor = mp_selfie.SelfieSegmentation(model_selection=1)

# ---------------- MODEL ----------------
actions = np.array([
    'help', 'see you later', 'i love you',
    'absolute cinema', '67', 'please', 'jojo', 'magic', 'hello', 'horse'
])

model = load_model('sign_model.h5')
sequence_length = 30
threshold = 0.8

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image, model_mp):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model_mp.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility]
                     for res in results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33 * 4)
    lh = np.array([[res.x, res.y, res.z]
                   for res in results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z]
                   for res in results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([pose, lh, rh])


# ---------------- PREPROCESSING ----------------
def make_relative(keypoints):
    pose = keypoints[:33*4]
    lh = keypoints[33*4:33*4+21*3]
    rh = keypoints[33*4+21*3:]

    lh = lh.reshape(21, 3)
    rh = rh.reshape(21, 3)

    if np.any(lh):
        lh = lh - lh[0]
    if np.any(rh):
        rh = rh - rh[0]

    return np.concatenate([pose, lh.flatten(), rh.flatten()])


def normalize_sequence(seq):
    seq = np.array(seq)
    return (seq - np.mean(seq)) / (np.std(seq) + 1e-6)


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

        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # ---------------- PREDICTION ----------------
        keypoints = make_relative(extract_keypoints(results))
        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        detected_action = "NONE"

        if len(sequence) == sequence_length:
            input_seq = normalize_sequence(sequence)
            res = model.predict(np.expand_dims(input_seq, axis=0), verbose=0)[0]
            pred_class = np.argmax(res)
            confidence = res[pred_class]

            predictions.append(pred_class)
            predictions = predictions[-10:]

            if len(predictions) >= 10:
                last_preds = predictions[-10:]
                most_common = np.bincount(last_preds).argmax()
                consistency = np.mean(np.array(last_preds) == most_common)

                if confidence > threshold and most_common == pred_class and consistency > 0.8:
                    detected_action = actions[pred_class]
                    sentence = [detected_action]
                else:
                    sentence = ["NONE"]

        # ---------------- MAGIC ----------------
        if detected_action == "magic":
            spawn_trail_particles(results, image)
            if last_action != "magic":
                if results.right_hand_landmarks:
                    x = np.mean([lm.x for lm in results.right_hand_landmarks.landmark])
                    y = np.mean([lm.y for lm in results.right_hand_landmarks.landmark])
                    spawn_sparkles(x, y, image)
                if results.left_hand_landmarks:
                    x = np.mean([lm.x for lm in results.left_hand_landmarks.landmark])
                    y = np.mean([lm.y for lm in results.left_hand_landmarks.landmark])
                    spawn_sparkles(x, y, image)

                    # ---------------- ABSOLUTE CINEMA ----------------
        if detected_action == "absolute cinema" and last_action != "absolute cinema":
            bw_active = True
            bw_start_time = time.time()

        if bw_active:
            if time.time() - bw_start_time < bw_duration:
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                bw_active = False
                # ---------------- JOJO ----------------
        if detected_action == "jojo" and last_action != "jojo":
            sound_jojo.play()  # plays once when jojo is first detected


        # ---------------- SEGMENTATION (runs every frame) ----------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        seg_results = segmentor.process(rgb)
        mask = seg_results.segmentation_mask

        mask_bin = (mask > 0.6).astype(np.uint8)
        mask_bin = cv2.GaussianBlur(mask_bin.astype(np.float32), (15, 15), 0)
        mask_3ch = np.stack([mask_bin] * 3, axis=-1)

        person_cutout = (image * mask_3ch).astype(np.uint8)

        # ---------------- HORSE CLONES ----------------
        clone_layer = np.zeros_like(image)

        if detected_action == "horse" and not clones_active:
            clones_active = True
            clone_start_time = time.time()
            sound_naruto.play()

        if clones_active:
            elapsed = time.time() - clone_start_time

            if elapsed > clone_duration:
                clones_active = False
            else:
                h, w = image.shape[:2]
                for dx, dy, scale in clone_offsets:
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    scaled = cv2.resize(person_cutout, (new_w, new_h))

                    cx = w // 2 + dx - new_w // 2
                    cy = h // 2 + dy - new_h // 2

                    x1 = max(0, cx)
                    y1 = max(0, cy)
                    x2 = min(w, cx + new_w)
                    y2 = min(h, cy + new_h)

                    sx1 = x1 - cx
                    sy1 = y1 - cy
                    sx2 = sx1 + (x2 - x1)
                    sy2 = sy1 + (y2 - y1)

                    if x2 > x1 and y2 > y1:
                        clone_region = scaled[sy1:sy2, sx1:sx2]
                        clone_mask = (clone_region.sum(axis=2) > 0)
                        clone_mask_3ch = np.stack([clone_mask] * 3, axis=-1)
                        clone_layer[y1:y2, x1:x2] = np.where(
                            clone_mask_3ch,
                            clone_region,
                            clone_layer[y1:y2, x1:x2]
                        )

                # paste clones behind main person
                image = np.where(clone_layer > 0, clone_layer, image).astype(np.uint8)
                # paste main person on top
                image = np.where(mask_3ch > 0.5, person_cutout, image).astype(np.uint8)

        last_action = detected_action

        overlay = image.copy()

        for p in particles:
            p.pos += p.vel
            p.life -= 1
            alpha = p.life / 25
            size = max(2, int(6 * alpha))
            cv2.circle(image, tuple(p.pos.astype(int)), size, p.color, -1)
            cv2.circle(overlay, tuple(p.pos.astype(int)), size * 3, p.color, -1)

        image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
        particles[:] = [p for p in particles if p.life > 0]

        cv2.rectangle(image, (0, 0), (1000, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Sign Detection", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()