import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model


particles = []
FINGERTIPS = [4, 8, 12, 16, 20]

class Particle:
    def __init__(self, x, y):
        self.pos = np.array([x, y], dtype=float)
        self.vel = np.random.randn(2) * 1.5
        self.life = np.random.randint(10, 25)
        self.color = tuple(np.random.randint(150, 255, size=3).tolist())

def spawn_sparkles(x, y, frame):
    img_x = int(x * frame.shape[1])
    img_y = int(y * frame.shape[0])
    for _ in range(40):  # burst effect
        particles.append(Particle(img_x, img_y))

def spawn_trail_particles(results, image):
    if results.right_hand_landmarks:
        h, w, _ = image.shape

        for idx in FINGERTIPS:
            lm = results.right_hand_landmarks.landmark[idx]
            x = int(lm.x * w)
            y = int(lm.y * h)

            for _ in range(4):
                particles.append(Particle(x, y))


actions = np.array([
    'help', 'see you later', 'i love you',
    'absolute cinema', '67', 'please', 'jojo', 'magic', 'hello','horse'
])

model = load_model('sign_model.h5')
sequence_length = 30
threshold = 0.8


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

def normalize_keypoints(keypoints):
    mean = np.mean(keypoints)
    std = np.std(keypoints) + 1e-6
    return (keypoints - mean) / std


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


        keypoints = normalize_keypoints(extract_keypoints(results))
        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        detected_action = "NONE"

        if len(sequence) == sequence_length:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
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


        if detected_action == "magic":
            spawn_trail_particles(results, image)
            if last_action != "magic":
                if results.right_hand_landmarks:
                    x = np.mean([lm.x for lm in results.right_hand_landmarks.landmark])
                    y = np.mean([lm.y for lm in results.right_hand_landmarks.landmark])
                    spawn_sparkles(x, y, image)

        last_action = detected_action


        for p in particles:
            p.pos += p.vel
            p.life -= 1

            alpha = p.life / 25
            size = max(2, int(6 * alpha))

            cv2.circle(image, tuple(p.pos.astype(int)), size, p.color, -1)

        particles[:] = [p for p in particles if p.life > 0]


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