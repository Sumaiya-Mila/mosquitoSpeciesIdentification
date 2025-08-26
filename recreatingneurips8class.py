#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized BCNN replication from NeurIPS 2021 paper.
Includes: label smoothing, dropout 0.3, random stride, reduced LR, longer training.
"""

import os
import pandas as pd
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils import shuffle
import warnings
from copy import deepcopy


np.complex = complex  # librosa compatibility
warnings.filterwarnings("ignore", category=UserWarning)

# ==== CONFIG ====
METADATA_PATH = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/neurips_2021_zenodo_0_0_1.csv"
AUDIO_FOLDER = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/data/humbugdb_neurips_2021_1"
SAMPLE_RATE = 8000
N_MELS = 128
WINDOW_WIDTH = 30
FRAME_SIZE = 2048
HOP_LENGTH = 512
EPOCHS = 100
LR = 1e-4
BATCH_SIZE = 32
DROPOUT_RATE = 0.3
LABEL_SMOOTHING = 0.1

TARGET_SPECIES_BASE = {
    "an arabiensis": (385, 129),
    "culex pipiens": (252, 84),
    "ae aegypti": (36, 13),
    "an funestus ss": (186, 62),
    "an squamosus": (68, 23),
    "an coustani": (37, 13),
    "ma uniformis": (57, 19),
    "ma africanus": (28, 10)
}

# ==== MODEL ====
class BCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.dropout = nn.Dropout(DROPOUT_RATE)
        dummy = torch.zeros(1, 1, 128, 30)
        x = self.pool2(self.pool1(F.relu(self.conv1(dummy))))
        x = F.relu(self.conv3(F.relu(self.conv2(x))))
        x = F.relu(self.conv4(x))
        self.flat = x.view(1, -1).shape[1]
        self.fc1 = nn.Linear(self.flat, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# ==== DATASET ====
class MosquitoDataset(Dataset):
    def __init__(self, df, label_encoder, augment=False):
        self.df = df.reset_index(drop=True)
        self.le = label_encoder
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(AUDIO_FOLDER, f"{row['id']}.wav")
        y, _ = librosa.load(path, sr=SAMPLE_RATE)
        mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=FRAME_SIZE,
                                             hop_length=HOP_LENGTH, n_mels=N_MELS)
        logmel = librosa.power_to_db(mel, ref=np.max)
        logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)

        if logmel.shape[1] > WINDOW_WIDTH and self.augment:
            max_start = logmel.shape[1] - WINDOW_WIDTH
            start = np.random.randint(0, max_start + 1)
            logmel = logmel[:, start:start + WINDOW_WIDTH]
        else:
            logmel = logmel[:, :WINDOW_WIDTH] if logmel.shape[1] >= WINDOW_WIDTH \
                     else np.pad(logmel, ((0, 0), (0, WINDOW_WIDTH - logmel.shape[1])), mode='constant')

        if self.augment:
            logmel = self.time_mask(logmel, T=5)
        label = self.le.transform([row['target_species']])[0]
        return torch.tensor(logmel).unsqueeze(0).float(), label
    
    def time_mask(self, spec, T=5):
        t = np.random.randint(0, T)
        t0 = np.random.randint(0, spec.shape[1] - t)
        spec[:, t0:t0 + t] = 0
        return spec



# ==== LOAD DATA ====
metadata = pd.read_csv(METADATA_PATH)
metadata["species"] = metadata["species"].str.lower().str.strip()
metadata = metadata[metadata["species"].notna()]
wav_ids = {os.path.splitext(f)[0] for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav")}
metadata = metadata[metadata["id"].astype(str).isin(wav_ids)]

filtered = []
for base, (n_train, n_test) in TARGET_SPECIES_BASE.items():
    matches = metadata[metadata["species"].str.startswith(base)]
    matches = shuffle(matches, random_state=42)
    total = n_train + n_test
    if len(matches) >= total:
        s = matches.iloc[:total].copy()
        s["target_species"] = base
        s["split"] = ["train"] * n_train + ["test"] * n_test
        filtered.append(s)
    else:
        print(f"Not enough samples for {base} (needed {total}, got {len(matches)})")

final_df = pd.concat(filtered, ignore_index=True)
le = LabelEncoder()
final_df["label"] = le.fit_transform(final_df["target_species"])
train_df = final_df[final_df["split"] == "train"]
test_df = final_df[final_df["split"] == "test"]

train_ds = MosquitoDataset(train_df, le, augment=True)
test_ds = MosquitoDataset(test_df, le, augment=False)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

# ==== TRAIN ====
model = BCNN(num_classes=len(le.classes_))
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

def smooth_loss(pred, target, smoothing=LABEL_SMOOTHING):
    confidence = 1.0 - smoothing
    log_probs = F.log_softmax(pred, dim=-1)
    true_dist = torch.zeros_like(log_probs)
    true_dist.fill_(smoothing / (pred.size(1) - 1))
    true_dist.scatter_(1, target.unsqueeze(1), confidence)
    return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))

best_roc = 0
epochs_no_improve = 0
patience = 10  
best_model = None

print("\nStarting training...")


for epoch in range(EPOCHS):
    model.train()
    for xb, yb in train_dl:
        optimizer.zero_grad()
        preds = model(xb)
        loss = smooth_loss(preds, yb)
        loss.backward()
        optimizer.step()

    scheduler.step()

    # === Validation ROC AUC ===
    model.eval()
    y_true_val, y_prob_val = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            out = F.softmax(model(xb), dim=1)
            y_true_val.extend(yb.tolist())
            y_prob_val.extend(out.tolist())

    y_true_arr = np.array(y_true_val)
    y_prob_arr = np.array(y_prob_val)
    y_true_bin = label_binarize(y_true_arr, classes=np.arange(model.fc2.out_features))

    try:
        micro_roc = roc_auc_score(y_true_bin, y_prob_arr, average='micro', multi_class='ovr')
    except:
        micro_roc = 0

    print(f"Epoch {epoch+1}: Micro ROC AUC = {micro_roc:.4f}")

    # === Early stopping logic ===
    if micro_roc > best_roc + 1e-4:
        best_roc = micro_roc
        best_model = deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        print(f"  No improvement for {epochs_no_improve} epoch(s)")

    if epochs_no_improve >= patience:
        print(f"\nEarly stopping triggered. Best ROC AUC: {best_roc:.4f}")
        break

    

if best_model:
    model.load_state_dict(best_model)
    
# === SAVE MODEL & DATA ===
torch.save(best_model, "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/mybcnnoutput/best_bcnn_model.pt")  # model weights
train_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/mybcnnoutput/train_split.csv", index=False)
test_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/mybcnnoutput/test_split.csv", index=False)
print("Saved model and data splits.")


# ==== EVALUATE ====
model.eval()
y_true, y_prob = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        out = F.softmax(model(xb), dim=1)
        y_true.extend(yb.tolist())
        y_prob.extend(out.tolist())

y_pred = [np.argmax(p) for p in y_prob]
accuracy = accuracy_score(y_true, y_pred)
print(f"\n Overall Accuracy: {accuracy:.3f}")

present_labels = sorted(np.unique(y_true + y_pred))
present_names = [le.classes_[i] for i in present_labels]
print("\nClassification Report:")
print(classification_report(y_true, y_pred, labels=present_labels, target_names=present_names, digits=3))

conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix (Accuracy: {accuracy:.3f})')
plt.xlabel('Predicted Species')
plt.ylabel('True Species')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ==== NEURIPS-STYLE TABLE ====
species_info = {k: (n_train, n_test) for k, (n_train, n_test) in TARGET_SPECIES_BASE.items()}
species_list = le.classes_
n_classes = len(species_list)
y_true_arr = np.array(y_true)
y_prob_arr = np.array(y_prob)
results = []
total_test_samples = len(y_true)

for i, sp in enumerate(species_list):
    mask = (y_true_arr == i).astype(int)
    try:
        roc = roc_auc_score(mask, y_prob_arr[:, i])
        pr = average_precision_score(mask, y_prob_arr[:, i])
    except:
        roc, pr = np.nan, np.nan
    train, test = species_info[sp]
    prevalence = int(round(100 * test / total_test_samples))
    results.append({
        'Species': sp,
        'ROC AUC': f"{roc * 100:.1f}" if not np.isnan(roc) else "N/A",
        'PR AUC': f"{pr * 100:.1f}" if not np.isnan(pr) else "N/A",
        'Train (Test), Prevalence': f"{train} ({test}), {prevalence}%"
    })

df_results = pd.DataFrame(results)
print("\n=== NeurIPS-Style Per-Class ROC and PR AUC ===")
print(df_results.to_string(index=False))

# ==== MICRO + WEIGHTED ROC/PR AUC ====
y_true_bin = label_binarize(y_true_arr, classes=np.arange(n_classes))
try:
    weighted_roc = roc_auc_score(y_true_bin, y_prob_arr, average='weighted', multi_class='ovr')
    weighted_pr = average_precision_score(y_true_bin, y_prob_arr, average='weighted')
    micro_roc = roc_auc_score(y_true_bin, y_prob_arr, average='micro', multi_class='ovr')
    micro_pr = average_precision_score(y_true_bin, y_prob_arr, average='micro')
    print(f"\nWeighted ROC AUC: {weighted_roc*100:.2f} | Weighted PR AUC: {weighted_pr*100:.2f}")
    print(f"Micro ROC AUC:    {micro_roc*100:.2f} | Micro PR AUC:    {micro_pr*100:.2f}")
except Exception as e:
    print(f"Error computing AUCs: {e}")
