import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

actions = np.array(['help', 'see you later', 'thank you', 'i love you', 'absolute cinema'])  # must match collect_data.py
sequence_length = 30
DATA_PATH = 'MP_Data'


sequences, labels = [], []
label_map = {label: num for num, label in enumerate(actions)}

for action in actions:
    for sequence in np.array(os.listdir(os.path.join(DATA_PATH, action))).astype(int):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy"))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)
print(f"Data shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = Sequential([
    LSTM(64, return_sequences=True, activation='relu', input_shape=(30, X.shape[2])),
    LSTM(128, return_sequences=True, activation='relu'),
    LSTM(64, return_sequences=False, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(actions.shape[0], activation='softmax')
])

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)

model.fit(X_train, y_train, epochs=500, validation_data=(X_test, y_test), callbacks=[early_stop])

model.save('sign_model.h5')
print("Model saved!")

from sklearn.metrics import accuracy_score, confusion_matrix
yhat = np.argmax(model.predict(X_test), axis=1)
ytrue = np.argmax(y_test, axis=1)
print(f"Accuracy: {accuracy_score(ytrue, yhat)}")
print(f"Confusion matrix:\n{confusion_matrix(ytrue, yhat)}")