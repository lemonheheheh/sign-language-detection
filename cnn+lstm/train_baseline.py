import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense

# -------- SETTINGS --------
actions = np.array(['absolute cinema', 'i love you'])
DATA_PATH = 'data'
sequence_length = 30
IMG_SIZE = 64
# --------------------------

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

X = np.array(sequences)
y = to_categorical(labels)

print("Data shape:", X.shape)

# -------- SPLIT --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------- MODEL --------
model = Sequential([
    TimeDistributed(Conv2D(16, (3,3), activation='relu'), input_shape=(30, 64, 64, 3)),
    TimeDistributed(MaxPooling2D()),

    TimeDistributed(Conv2D(32, (3,3), activation='relu')),
    TimeDistributed(MaxPooling2D()),

    TimeDistributed(Flatten()),

    LSTM(64),

    Dense(64, activation='relu'),
    Dense(actions.shape[0], activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------- TRAIN --------
model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_test, y_test)
)



from sklearn.metrics import accuracy_score, confusion_matrix

# Predictions
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

# Accuracy
accuracy = accuracy_score(y_true, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))


model.save("cnn_lstm_baseline.h5")