"""
Human Emotion Recognition from Audio using a CNN on Mel Spectrograms
=====================================================================
Goal    : Listen to a short speech clip and predict the speaker's emotion
          (angry, disgust, fear, happy, neutral, sad, surprise).
Dataset : TESS - Toronto Emotional Speech Set (2800 clips, 2 actresses,
          200 words x 7 emotions each).
Idea    : Turn each sound into an IMAGE (a Mel Spectrogram), then classify
          that image with a Convolutional Neural Network (CNN).

Run     : python emotion_recognition.py
"""

import os
import glob
import json
import numpy as np
import pandas as pd
import librosa                                   # audio loading + feature extraction
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa.display
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

np.random.seed(42)
tf.random.set_seed(42)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ----------------------------- SETTINGS -----------------------------
DATA_DIR = "data/TESS"      # folder that contains the TESS .wav files
SR = 22050                  # sample rate: audio is resampled to 22,050 samples/sec
DURATION = 2.0              # every clip is cut/padded to exactly 2 seconds
N_MELS = 64                 # number of Mel frequency bands (height of the "image")
CACHE = "data/features.npz" # extracted features are cached so reruns are fast

# ---------------------------------------------------------------------
# STEP 1: FIND FILES AND READ LABELS FROM FILE NAMES
# ---------------------------------------------------------------------
# TESS file names look like  OAF_back_angry.wav  ->  speaker_WORD_emotion
# so we get the emotion from the end of the name and the word from the middle.
EMOTION_MAP = {"angry": "angry", "disgust": "disgust", "fear": "fear",
               "happy": "happy", "neutral": "neutral", "sad": "sad",
               "ps": "surprise", "pleasant": "surprise"}   # "ps" = pleasant surprise

def parse_name(path):
    name = os.path.basename(path).replace(".wav", "")
    parts = name.split("_")
    speaker, word, emo = parts[0], parts[1], parts[-1].lower()
    return speaker, word, EMOTION_MAP[emo]

files = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True))
meta = pd.DataFrame([(f, *parse_name(f)) for f in files],
                    columns=["path", "speaker", "word", "emotion"])
print("Total audio files:", len(meta))
print(meta["emotion"].value_counts())

# ---------------------------------------------------------------------
# STEP 2: FEATURE EXTRACTION  (Audio -> Mel Spectrogram)
# ---------------------------------------------------------------------
# A Mel spectrogram shows HOW MUCH ENERGY is present at each frequency
# (y-axis, on the human-hearing "Mel" scale) at each moment (x-axis).
# Emotions change pitch, loudness and tone, which show up as visible
# patterns -> perfect input for a CNN.
def extract_mel(path):
    y, _ = librosa.load(path, sr=SR, duration=DURATION)       # load + resample
    target_len = int(SR * DURATION)
    y = np.pad(y, (0, max(0, target_len - len(y))))[:target_len]  # pad/cut to 2 s
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                         n_fft=1024, hop_length=512)
    return librosa.power_to_db(mel, ref=np.max)    # convert power to decibels (log scale)

if os.path.exists(CACHE):
    print("Loading cached features...")
    X = np.load(CACHE)["X"]
else:
    print("Extracting Mel spectrograms (takes a minute or two)...")
    X = np.array([extract_mel(p) for p in meta["path"]])
    np.savez_compressed(CACHE, X=X)
print("Feature array shape:", X.shape, "(samples, mel bands, time frames)")

# Encode text labels (angry, sad...) as numbers 0..6
le = LabelEncoder()
y = le.fit_transform(meta["emotion"])
class_names = list(le.classes_)

# ---------------------------------------------------------------------
# STEP 3: TRAIN / VALIDATION / TEST SPLIT
# ---------------------------------------------------------------------
# IMPORTANT: TESS repeats the same 200 words for every emotion. If we split
# randomly, the same word could be in both train and test and the model could
# "cheat" by recognising the word. So we split BY WORD (GroupShuffleSplit):
# a word that appears in the test set is never seen during training.
groups = meta["word"].values
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
trainval_idx, test_idx = next(gss.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
tr_rel, val_rel = next(gss2.split(X[trainval_idx], y[trainval_idx], groups[trainval_idx]))
train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]
print(f"Train: {len(train_idx)} | Validation: {len(val_idx)} | Test: {len(test_idx)}")

# Normalise using TRAIN statistics only (never peek at test data)
mean, std = X[train_idx].mean(), X[train_idx].std()
Xn = ((X - mean) / std)[..., np.newaxis]          # add channel axis -> (N, 64, 87, 1)
X_train, y_train = Xn[train_idx], y[train_idx]
X_val, y_val = Xn[val_idx], y[val_idx]
X_test, y_test = Xn[test_idx], y[test_idx]

# ---------------------------------------------------------------------
# STEP 4: BUILD THE CNN
# ---------------------------------------------------------------------
# Conv layers learn small local patterns (edges, pitch contours) in the
# spectrogram; pooling shrinks the image; Dense layers make the decision.
model = models.Sequential([
    layers.Input(shape=X_train.shape[1:]),
    layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),            # keeps training stable
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.GlobalAveragePooling2D(),        # one number per filter
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.4),                    # randomly switch off neurons -> less over-fitting
    layers.Dense(len(class_names), activation="softmax"),   # 7 emotion probabilities
], name="Emotion_CNN")
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ---------------------------------------------------------------------
# STEP 5: TRAIN
# ---------------------------------------------------------------------
cbs = [callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
       callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=40, batch_size=32, callbacks=cbs, verbose=2)

# ---------------------------------------------------------------------
# STEP 6: EVALUATE ON THE UNSEEN TEST SET
# ---------------------------------------------------------------------
probs = model.predict(X_test, verbose=0)
pred = probs.argmax(axis=1)                         # class with highest probability
acc = accuracy_score(y_test, pred)
print(f"\nTEST ACCURACY: {acc*100:.2f}%")
report = classification_report(y_test, pred, target_names=class_names, output_dict=True)
print(classification_report(y_test, pred, target_names=class_names))

# ---------------------------------------------------------------------
# STEP 7: SAVE RESULTS, PLOTS AND MODEL
# ---------------------------------------------------------------------
json.dump({"test_accuracy": acc, "classes": class_names, "report": report},
          open("results/metrics.json", "w"), indent=2)
model.save("models/emotion_cnn.keras")

# Plot 1: accuracy / loss curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["accuracy"], label="train"); ax[0].plot(hist.history["val_accuracy"], label="validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(hist.history["loss"], label="train"); ax[1].plot(hist.history["val_loss"], label="validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig("results/training_curves.png", dpi=120); plt.close()

# Plot 2: confusion matrix (rows = true emotion, columns = predicted)
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(6.5, 5.5))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.yticks(range(len(class_names)), class_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (accuracy {acc*100:.1f}%)")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=120); plt.close()

# Plot 3: one example Mel spectrogram per emotion (what the CNN "sees")
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, emo in zip(axes.ravel(), class_names):
    i = meta.index[meta["emotion"] == emo][0]
    librosa.display.specshow(X[i], sr=SR, hop_length=512, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title(emo)
axes.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig("results/mel_spectrograms.png", dpi=110); plt.close()
print("Saved metrics, plots and model.")
