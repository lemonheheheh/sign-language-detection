import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model


actions = np.array([
    'help', 'see you later', 'i love you',
    'absolute cinema', '67', 'please', 'jojo'
])

model = load_model('sign_model.h5')
sequence_length = 30
threshold = 0.8  # lowered for better detection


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
# ---------------------------

sequence = []
sentence = []
predictions = []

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

        # Extract + normalize keypoints
        keypoints = extract_keypoints(results)
        keypoints = normalize_keypoints(keypoints)

        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        if len(sequence) == sequence_length:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            pred_class = np.argmax(res)
            confidence = res[pred_class]

            predictions.append(pred_class)

            # Only decide if we have enough history
            if len(predictions) >= 10:
                last_preds = predictions[-10:]
                most_common = np.bincount(last_preds).argmax()
                consistency = np.mean(np.array(last_preds) == most_common)

                # ✅ Conditions for VALID prediction
                if (
                        confidence > threshold and  # high confidence
                        most_common == pred_class and  # stable class
                        consistency > 0.8  # at least 70% agreement
                ):
                    sentence = [actions[pred_class]]
                else:
                    sentence = ["NONE"]


        if len(sentence) > 1:
            sentence = sentence[-1:]

        # Display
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