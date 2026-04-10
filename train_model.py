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
    'absolute cinema', '67', 'please', 'jojo', 'magic','hello','horse'
])

sequence_length = 30
DATA_PATH = 'MP_Data'

# ---------------- PREPROCESSING ----------------

def make_relative(keypoints):
    """
    Make hand keypoints relative to wrist (removes position dependency)
    """
    pose = keypoints[:33*4]
    lh = keypoints[33*4:33*4 + 21*3]
    rh = keypoints[33*4 + 21*3:]

    # reshape hands
    lh = lh.reshape(21, 3)
    rh = rh.reshape(21, 3)

    # subtract wrist (index 0)
    if np.any(lh):
        lh = lh - lh[0]
    if np.any(rh):
        rh = rh - rh[0]

    return np.concatenate([pose, lh.flatten(), rh.flatten()])


def normalize_sequence(sequence):
    """
    Normalize across FULL sequence (better for LSTM)
    """
    sequence = np.array(sequence)
    mean = np.mean(sequence)
    std = np.std(sequence) + 1e-6
    return (sequence - mean) / std


# ---------------- LOAD DATA ----------------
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

            # 🔥 NEW: make relative
            res = make_relative(res)

            window.append(res)

        # 🔥 NEW: normalize entire sequence
        window = normalize_sequence(window)

        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
labels_array = np.array(labels)

print(f"Data shape: {X.shape}")

# ---------------- SHUFFLE ----------------
X, labels_array = shuffle(X, labels_array, random_state=42)

# ---------------- SPLIT ----------------
X_train, X_test, y_train_labels, y_test_labels = train_test_split(
    X,
    labels_array,
    test_size=0.2,
    stratify=labels_array,
    random_state=42
)

# ---------------- ONE HOT ----------------
y_train = to_categorical(y_train_labels)
y_test = to_categorical(y_test_labels)

# ---------------- CLASS WEIGHTS ----------------
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_labels),
    y=y_train_labels
)

class_weights = dict(zip(np.unique(y_train_labels), class_weights_array))
print("Class weights:", class_weights)

# ---------------- MODEL ----------------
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

# ---------------- TRAIN ----------------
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

# ---------------- SAVE ----------------
model.save('sign_model.h5')
print("Model saved!")

# ---------------- EVAL ----------------
from sklearn.metrics import accuracy_score, confusion_matrix

yhat = np.argmax(model.predict(X_test), axis=1)
ytrue = np.argmax(y_test, axis=1)

print(f"Accuracy: {accuracy_score(ytrue, yhat)}")
print(f"Confusion matrix:\n{confusion_matrix(ytrue, yhat)}")

# ---------------- DATA CHECK ----------------
print("\n--- DATA DISTRIBUTION ---")
for action in actions:
    try:
        sequences = os.listdir(os.path.join(DATA_PATH, action))
        print(f"{action}: {len(sequences)} sequences")
    except:
        print(f"{action}: FOLDER NOT FOUND")