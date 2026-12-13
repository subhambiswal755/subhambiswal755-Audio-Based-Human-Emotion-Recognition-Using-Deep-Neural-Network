"""
Stricter test: SPEAKER-INDEPENDENT evaluation
=============================================
TESS has only two speakers (OAF = older actress, YAF = younger actress).
In the main script both speakers appear in train AND test, so the model can
get ~100% by learning each speaker's voice. Here we are tougher:

    Train on speaker OAF only  ->  test on speaker YAF (a voice never heard).

This tells us how well the model generalises to a NEW person.
Run AFTER emotion_recognition.py (it re-uses the cached features).
"""
import glob, os, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

np.random.seed(42); tf.random.set_seed(42)

# Rebuild the same metadata table (same file order as the main script)
files = sorted(glob.glob("data/TESS/**/*.wav", recursive=True))
speaker = np.array([os.path.basename(f).split("_")[0] for f in files])
emo_raw = [os.path.basename(f).replace(".wav", "").split("_")[-1].lower() for f in files]
emo = ["surprise" if e in ("ps", "pleasant") else e for e in emo_raw]
y = LabelEncoder().fit_transform(emo)
class_names = sorted(set(emo))

X = np.load("data/features.npz")["X"]                 # cached Mel spectrograms
tr, te = np.where(speaker == "OAF")[0], np.where(speaker == "YAF")[0]
mean, std = X[tr].mean(), X[tr].std()                 # normalise with TRAIN stats only
Xn = ((X - mean) / std)[..., None]

model = models.Sequential([
    layers.Input(shape=Xn.shape[1:]),
    layers.Conv2D(16, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(2),
    layers.GlobalAveragePooling2D(), layers.Dense(64, activation="relu"), layers.Dropout(0.4),
    layers.Dense(len(class_names), activation="softmax")])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(Xn[tr], y[tr], validation_split=0.15, epochs=30, batch_size=32, verbose=2,
          callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])

pred = model.predict(Xn[te], verbose=0).argmax(1)
acc = accuracy_score(y[te], pred)
print(f"\nSPEAKER-INDEPENDENT accuracy (train OAF -> test YAF): {acc*100:.2f}%")
print(classification_report(y[te], pred, target_names=class_names))
json.dump({"train_speaker": "OAF", "test_speaker": "YAF", "accuracy": acc},
          open("results/speaker_independent_metrics.json", "w"), indent=2)
