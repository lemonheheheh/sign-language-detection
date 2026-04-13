import cv2
import numpy as np
import os

# -------- SETTINGS --------
actions = np.array(['absolute cinema', 'i love you'])  # your 2 classes
no_sequences = 15
sequence_length = 30
start_folder = 0
DATA_PATH = 'data_test'   # DIFFERENT from MP_Data
# --------------------------

# Create folders
for action in actions:
    for sequence in range(start_folder, start_folder + no_sequences):
        os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

cap = cv2.VideoCapture(0)

for action in actions:
    for sequence in range(start_folder, start_folder + no_sequences):
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret:
                break

            # Flip for natural webcam feel (optional but nice)
            frame = cv2.flip(frame, 1)

            # Display text
            if frame_num == 0:
                cv2.putText(frame, f'GET READY - {action.upper()} - Video {sequence}',
                            (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 0), 3)
                cv2.imshow('Collection', frame)
                cv2.waitKey(2000)
            else:
                cv2.putText(frame, f'Collecting: {action} | Seq {sequence} | Frame {frame_num}',
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255), 2)
                cv2.imshow('Collection', frame)

            # ✅ SAVE IMAGE INSTEAD OF KEYPOINTS
            save_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.jpg")
            cv2.imwrite(save_path, frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()