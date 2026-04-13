import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# -------- SETTINGS --------
actions = np.array(['absolute cinema', 'i love you'])
DATA_PATH = 'data_test'
sequence_length = 30
IMG_SIZE = 64
# --------------------------

model = load_model("cnn_lstm_baseline.h5")

sequences, labels = [], []
label_map = {label: num for num, label in enumerate(actions)}

for action in actions:
    path = os.path.join(DATA_PATH, action)

    for seq in os.listdir(path):
        frames = []

        for frame_num in range(sequence_length):
            img_path = os.path.join(path, seq, f"{frame_num}.jpg")

            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0

            frames.append(img)

        if len(frames) == sequence_length:
            sequences.append(frames)
            labels.append(label_map[action])

X_test = np.array(sequences)
y_true = np.array(labels)

# -------- PREDICT --------
y_pred = np.argmax(model.predict(X_test), axis=1)

# -------- RESULTS --------
from sklearn.metrics import accuracy_score, confusion_matrix

print("\nREAL WORLD TEST:")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))