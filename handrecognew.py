import cv2 as cv
import numpy as np
import mediapipe as mp
import os
import pickle
import time
from spellchecker import SpellChecker

spell = SpellChecker()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


DATASET_PATH   = r'C:\Users\anand\OneDrive\Documents\handrecogfixed\asl_alphabet_train'
LANDMARKS_PATH = 'asl_landmarks.pkl'
MODEL_PATH     = 'asl_dense.h5'
ENCODER_PATH   = 'asl_label_encoder.pkl'

CLASSES = [
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    'del','space','nothing'
]

MAX_PER_CLASS = 1000

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_hand_landmarks(image_path, hands_model):
    img = cv.imread(image_path)
    if img is None:
        return None
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    results = hands_model.process(img_rgb)
    if not results.multi_hand_landmarks:
        return None
    hand_landmarks = results.multi_hand_landmarks[0]
    wrist = hand_landmarks.landmark[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return np.array(landmarks, dtype=np.float32)


################################ Load or Extract Landmarks ################################

if os.path.exists(LANDMARKS_PATH):
    print(f"\n[INFO] Found existing landmark file '{LANDMARKS_PATH}'. Loading...")
    with open(LANDMARKS_PATH, 'rb') as f:
        data = pickle.load(f)
    X, y_raw = data['X'], data['y']
    print(f"[INFO] Loaded {len(X)} samples across {len(set(y_raw))} classes.")

else:
    print("\nExtracting hand landmarks from dataset images...")
    print("MediaPipe loads once — this should now take 3-5 mins total.\n")

    X, y_raw      = [], []
    total_skipped = 0

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3
    ) as hands_model:

        for class_name in CLASSES:
            class_dir = os.path.join(DATASET_PATH, class_name)
            if not os.path.isdir(class_dir):
                print(f"  [WARN] Folder not found: {class_dir} — skipping")
                continue

            image_files = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            if MAX_PER_CLASS:
                image_files = image_files[:MAX_PER_CLASS]

            class_count, class_skipped = 0, 0
            for fname in image_files:
                fpath     = os.path.join(class_dir, fname)
                landmarks = extract_hand_landmarks(fpath, hands_model)
                if landmarks is not None:
                    X.append(landmarks)
                    y_raw.append(class_name)
                    class_count += 1
                else:
                    class_skipped += 1

            total_skipped += class_skipped
            print(f"  {class_name}: {class_count} extracted, {class_skipped} skipped")

    X     = np.array(X,     dtype=np.float32)
    y_raw = np.array(y_raw)
    print(f"\n[INFO] Total: {len(X)} samples extracted, {total_skipped} skipped.")

    with open(LANDMARKS_PATH, 'wb') as f:
        pickle.dump({'X': X, 'y': y_raw}, f)
    print(f"[INFO] Landmarks saved to '{LANDMARKS_PATH}'.")


################################ Encode + Split ################################

encoder   = LabelEncoder()
y_encoded = encoder.fit_transform(y_raw)
y_cat     = to_categorical(y_encoded).astype(int)

with open(ENCODER_PATH, 'wb') as f:
    pickle.dump(encoder, f)

n_classes = len(encoder.classes_)
print(f"\n[INFO] Classes ({n_classes}): {list(encoder.classes_)}")

x_train, x_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.15, random_state=42, stratify=y_encoded
)
print(f"[INFO] Train: {len(x_train)} | Test: {len(x_test)}")


################################ Train or Load Model ################################

if os.path.exists(MODEL_PATH):
    print(f"\n[INFO] Found existing model '{MODEL_PATH}'. Loading — delete to retrain.")
    model = load_model(MODEL_PATH)
else:
    print("\n[INFO] Training Dense classifier...")
    model = Sequential([
        Dense(512, activation='relu', input_shape=(63,)),
        BatchNormalization(), Dropout(0.4),
        Dense(256, activation='relu'),
        BatchNormalization(), Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(), Dropout(0.2),
        Dense(64,  activation='relu'),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=1)
    ]
    model.fit(x_train, y_train, epochs=100, batch_size=64,
              validation_split=0.1, callbacks=callbacks, verbose=1)
    print(f"\n[INFO] Model saved to '{MODEL_PATH}'.")

loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n[RESULT] Test Accuracy: {acc*100:.2f}%  |  Test Loss: {loss:.4f}")


################################ Real-Time Detection ################################

print("\n[INFO] Starting ASL detection.")
print("       Hold a sign STILL for 1 second to register it.")
print("       'c' = clear | 'd' = delete last letter | 'q' = quit\n")


HOLD_SECONDS   = 1.0
COOLDOWN_SEC   = 0.5 
THRESHOLD      = 0.75 

sentence          = []
current_letter    = None
hold_start        = None  
last_added_time   = 0      
last_added_letter = None  

cap = cv.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        now       = time.time()
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results   = hands.process(frame_rgb)

        detected_letter = None
        confidence      = 0.0

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255,255,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0,255,255), thickness=2))

            wrist   = hand_landmarks.landmark[0]
            lm_flat = []
            for lm in hand_landmarks.landmark:
                lm_flat.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])

            lm_array = np.array(lm_flat, dtype=np.float32).reshape(1, 63)
            res      = model.predict(lm_array, verbose=0)[0]

            confidence      = float(np.max(res))
            detected_letter = encoder.classes_[np.argmax(res)]

            # ── Stability logic ─────────────────────────────────────────────
            if confidence >= THRESHOLD:
                if detected_letter == current_letter:
                    held_for    = now - hold_start
                    cooldown_ok = (now - last_added_time) >= COOLDOWN_SEC

                    if held_for >= HOLD_SECONDS and cooldown_ok:
                        # Different from last committed letter — add it
                        if detected_letter != last_added_letter:
                            if detected_letter == 'del':
                                if sentence:
                                    sentence.pop()
                            elif detected_letter == 'space':
                                # Spell-check the word typed since the last space
                                last_space = len(sentence) - 1 - sentence[::-1].index(' ') if ' ' in sentence else -1
                                raw_word = ''.join(sentence[last_space+1:]).strip().lower()
                                if raw_word:
                                    corrected = spell.correction(raw_word)
                                    if corrected and corrected != raw_word:
                                        # Replace the raw letters with the corrected word
                                        del sentence[last_space+1:]
                                        sentence.extend(list(corrected.upper()))
                                sentence.append(' ')
                            elif detected_letter != 'nothing':
                                sentence.append(detected_letter)

                            last_added_letter = detected_letter
                            last_added_time   = now
                            # Reset hold so same letter needs another full hold to repeat
                            hold_start = now
                else:
                    # New prediction — reset timer
                    current_letter = detected_letter
                    hold_start     = now
            else:
                # Below threshold (hand moving) — reset timer
                current_letter = None
                hold_start     = None
            # ────────────────────────────────────────────────────────────────

            # Progress bar — fills up as you hold the sign
            held_for  = (now - hold_start) if hold_start else 0
            bar_fill  = min(held_for / HOLD_SECONDS, 1.0)
            bar_color = (0, 255, 0) if confidence >= THRESHOLD else (0, 165, 255)
            bar_y     = frame.shape[0] - 20

            cv.rectangle(frame, (10, bar_y - 10), (210, bar_y), (50, 50, 50), -1)
            cv.rectangle(frame, (10, bar_y - 10), (10 + int(bar_fill * 200), bar_y), bar_color, -1)
            cv.putText(frame, f"{detected_letter}: {confidence:.2f}", (10, bar_y - 15),
                cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Status text next to bar
            if bar_fill >= 1.0:
                status_text  = "READY"
                status_color = (0, 255, 0)
            else:
                status_text  = f"hold {HOLD_SECONDS - held_for:.1f}s"
                status_color = (180, 180, 180)
            cv.putText(frame, status_text, (220, bar_y - 3),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

        else:
            # No hand in frame — reset everything
            current_letter = None
            hold_start     = None

        # Sentence bar at top
        if len(sentence) > 15:
            sentence = sentence[-15:]

        # Split sentence into committed words (before last space) and current word (after)
        full_text = ''.join(sentence)
        if ' ' in full_text:
            last_sp   = full_text.rfind(' ')
            committed = full_text[:last_sp + 1]   
            pending   = full_text[last_sp + 1:]  
        else:
            committed = ''
            pending   = full_text

        cv.rectangle(frame, (0, 0), (640, 45), (30, 30, 30), -1)
        # Committed words in white, pending (unconfirmed) word in yellow
        cv.putText(frame, committed, (10, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        committed_w = cv.getTextSize(committed, cv.FONT_HERSHEY_SIMPLEX, 1, 2)[0][0]
        cv.putText(frame, pending, (10 + committed_w, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 220, 255), 2)

        cv.imshow('ASL Detector', frame)

        key = cv.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence          = []
            last_added_letter = None
        elif key == ord('d'):
            if sentence:
                sentence.pop()

cap.release()
cv.destroyAllWindows()