import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ---------------- SETTINGS ----------------
actions = np.array([
    'help', 'see you later', 'i love you',
    'absolute cinema', '67', 'please', 'jojo'
])

sequence_length = 30
DATA_PATH = 'MP_Data'


# -----------------------------------------

# -------- NORMALIZATION FUNCTION ----------
def normalize_keypoints(keypoints):
    mean = np.mean(keypoints)
    std = np.std(keypoints) + 1e-6
    return (keypoints - mean) / std


# -----------------------------------------

# -------- LOAD DATA -----------------------
sequences, labels = [], []
label_map = {label: num for num, label in enumerate(actions)}

for action in actions:
    action_path = os.path.join(DATA_PATH, action)

    if not os.path.exists(action_path):
        print(f"{action}: FOLDER NOT FOUND")
        continue

    for sequence in np.array(os.listdir(action_path)).astype(int):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(action_path, str(sequence), f"{frame_num}.npy"))

            # ✅ normalize each frame
            res = normalize_keypoints(res)

            window.append(res)

        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
labels_array = np.array(labels)

print(f"Data shape: {X.shape}")

# -------- SHUFFLE -------------------------
X, labels_array = shuffle(X, labels_array, random_state=42)

# -------- TRAIN TEST SPLIT (STRATIFIED) ---
X_train, X_test, y_train_labels, y_test_labels = train_test_split(
    X,
    labels_array,
    test_size=0.2,
    stratify=labels_array,
    random_state=42
)

# Convert to categorical AFTER split
y_train = to_categorical(y_train_labels)
y_test = to_categorical(y_test_labels)

# -------- CLASS WEIGHTS -------------------
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_labels),
    y=y_train_labels
)

class_weights = dict(zip(np.unique(y_train_labels), class_weights_array))
print("Class weights:", class_weights)

# -------- MODEL ---------------------------
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(sequence_length, X.shape[2])),
    Dropout(0.2),

    LSTM(128, return_sequences=True),
    Dropout(0.2),

    LSTM(64, return_sequences=False),

    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(actions.shape[0], activation='softmax')
])

model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

# -------- TRAINING ------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

model.fit(
    X_train,
    y_train,
    epochs=200,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    class_weight=class_weights
)

# -------- SAVE MODEL ----------------------
model.save('sign_model.h5')
print("Model saved!")

# -------- EVALUATION ----------------------
from sklearn.metrics import accuracy_score, confusion_matrix

yhat = np.argmax(model.predict(X_test), axis=1)
ytrue = np.argmax(y_test, axis=1)

print(f"Accuracy: {accuracy_score(ytrue, yhat)}")
print(f"Confusion matrix:\n{confusion_matrix(ytrue, yhat)}")

# -------- DATA CHECK ----------------------
print("\n--- DATA DISTRIBUTION ---")
for action in actions:
    try:
        sequences = os.listdir(os.path.join(DATA_PATH, action))
        print(f"{action}: {len(sequences)} sequences")
    except:
        print(f"{action}: FOLDER NOT FOUND")