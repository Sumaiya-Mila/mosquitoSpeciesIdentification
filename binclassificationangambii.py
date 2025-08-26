#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 20:04:55 2025

@author: mila.s
"""

import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

#  fix for librosa + numpy
np.complex = complex
warnings.filterwarnings("ignore", category=UserWarning)

# === CONFIG ===
METADATA_PATH = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/neurips_2021_zenodo_0_0_1.csv"
AUDIO_FOLDER = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/data/humbugdb_neurips_2021_1"
TARGET_SPECIES = "an gambiae ss"

SAMPLE_RATE = 8000
N_MELS = 128
WINDOW_WIDTH = 30
FRAME_SIZE = 2048
HOP_LENGTH = 512

# === CNN MODEL ===
class MozzBNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.dropout = nn.Dropout(0.2)

        dummy = torch.zeros(1, 1, 128, 30)
        x = self.pool1(F.relu(self.conv1(dummy)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        self.flat = x.view(1, -1).shape[1]

        self.fc1 = nn.Linear(self.flat, 128)
        self.fc2 = nn.Linear(128, 2)  # binary

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# === DATASET ===
class BinaryMosquitoDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path = os.path.join(AUDIO_FOLDER, f"{row['id']}.wav")
        y, _ = librosa.load(file_path, sr=SAMPLE_RATE)
        mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=FRAME_SIZE,
                                              hop_length=HOP_LENGTH, n_mels=N_MELS)
        logmel = librosa.power_to_db(mel, ref=np.max)
        if logmel.shape[1] < WINDOW_WIDTH:
            logmel = np.pad(logmel, ((0, 0), (0, WINDOW_WIDTH - logmel.shape[1])), mode="constant")
        else:
            logmel = logmel[:, :WINDOW_WIDTH]
        label = int(row["binary_label"])  # 1 for target species, 0 otherwise
        return torch.tensor(logmel).unsqueeze(0).float(), label

# === LOAD AND FILTER METADATA ===
metadata = pd.read_csv(METADATA_PATH)
wav_ids = [os.path.splitext(f)[0] for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav")]
metadata = metadata[metadata["id"].astype(str).isin(wav_ids)].copy()

# Binary label: 1 = target species, 0 = all other
metadata["binary_label"] = (metadata["species"] == TARGET_SPECIES).astype(int)

# Filter: need at least 2 positive and 2 negative samples for split
class_counts = metadata["binary_label"].value_counts()
print(class_counts)
print(metadata)
if class_counts.min() < 2:
    raise ValueError("Need at least 2 samples per class for binary classification split.")

# === TRAIN/TEST SPLIT ===
train_df, test_df = train_test_split(metadata, test_size=0.25, stratify=metadata["binary_label"])
train_ds = BinaryMosquitoDataset(train_df)
test_ds = BinaryMosquitoDataset(test_df)

train_dl = DataLoader(train_ds, batch_size=4, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=4)

# === TRAIN ===
model = MozzBNNv2()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

print(f"\n Training binary classifier for: {TARGET_SPECIES}")
for epoch in range(5):
    model.train()
    for xb, yb in train_dl:
        optimizer.zero_grad()
        preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} complete.")

# === EVALUATE ===
model.eval()
y_true, y_score, y_pred = [], [], []

with torch.no_grad():
    for xb, yb in test_dl:
        logits = model(xb)
        prob = F.softmax(logits, dim=1)
        y_true.extend(yb.tolist())
        y_score.extend(prob[:, 1].tolist())  # probability of class 1
        y_pred.extend(torch.argmax(prob, dim=1).tolist())

# === METRICS ===
roc_auc = roc_auc_score(y_true, y_score)
pr_auc = average_precision_score(y_true, y_score)
acc = accuracy_score(y_true, y_pred)
print(f"\n Accuracy: {acc:.3f}")
print(f" ROC AUC: {roc_auc:.3f}")
print(f"PR  AUC: {pr_auc:.3f}")
print("\n Classification Report:")
print(classification_report(y_true, y_pred, target_names=["not gambiae", "gambiae"]))

# === CONFUSION MATRIX ===
conf = confusion_matrix(y_true, y_pred)
sns.heatmap(conf, annot=True, fmt='d', cmap='Blues',
            xticklabels=["not gambiae", "gambiae"],
            yticklabels=["not gambiae", "gambiae"])
plt.title(f'Confusion Matrix - {TARGET_SPECIES}')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()
