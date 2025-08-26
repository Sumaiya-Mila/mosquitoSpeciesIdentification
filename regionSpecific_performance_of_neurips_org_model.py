#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 18:23:30 2025

@author: mila.s
"""

"""
This code pick "ifakara" for the region of interest; only ifakara has all 8 target species

updates from original neurips work:
- Auto-pick the single geographic region (from metadata) with the most samples across the 8 target classes.
- Restrict selection to that region only.
- Keep the original per-class train/test PERCENTAGE; if the region has fewer samples than the requested absolute counts, the absolute counts are proportionally downscaled to preserve the same percentage.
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
RANDOM_STATE = 42

# Original distribution (Train, Test) absolute counts; used to derive percentages
TARGET_SPECIES_BASE = {
    "an arabiensis": (385, 129),     # 36% train of total 514
    "culex pipiens": (252, 84),      # 24% train of total 336
    "ae aegypti": (36, 13),          # 3.6% train of total 49
    "an funestus ss": (186, 62),     # 17.5% train of total 248
    "an squamosus": (68, 23),        # 6.5% train of total 91
    "an coustani": (37, 13),         # 3.6% train of total 50
    "ma uniformis": (57, 19),        # 5.4% train of total 76
    "ma africanus": (28, 10)         # 2.8% train of total 38
}

# Columns to consider as "region" in priority order (first one that exists in the CSV will be used)
# REGION_COLUMNS_PRIORITY = ["place", "district", "province", "country", "location", "site"]
REGION_COLUMNS_PRIORITY = ["place"]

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

# ==== HELPERS ====
def pick_region_column(df: pd.DataFrame, priority=REGION_COLUMNS_PRIORITY) -> str:
    for col in priority:
        if col in df.columns:
            return col
    raise KeyError(f"No region-like column found. Expected one of {priority} in CSV.")

def compute_train_fraction(train_count: int, test_count: int) -> float:
    total = train_count + test_count
    return train_count / total if total > 0 else 0.75  # default fallback

# ==== LOAD DATA WITH REGION FILTER(UPDATED) ====
metadata = pd.read_csv(METADATA_PATH)

# Standardize species text and basic filtering
metadata["species"] = metadata["species"].str.lower().str.strip()
metadata = metadata[metadata["species"].notna()]

# Only keep rows for which WAV files actually exists
wav_ids = {os.path.splitext(f)[0] for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav")}
metadata = metadata[metadata["id"].astype(str).isin(wav_ids)]

# Determine which column to use as "region"
region_col = pick_region_column(metadata)
print(f"[Info] Using '{region_col}' as the region key.")

# Build target species list (prefix matching )
target_species_list = list(TARGET_SPECIES_BASE.keys())

# Find the region with the most total samples across the 8 target species
eligible = metadata[metadata["species"].str.startswith(tuple(target_species_list))]
if eligible.empty:
    raise ValueError("No rows found for the 8 target species in the metadata after WAV filtering.")

region_counts = eligible.groupby(region_col)["species"].count()
best_region = region_counts.idxmax()
print(f"[Info] Selected region: {best_region} (n={region_counts.loc[best_region]})")

# Restrict to the best region
region_meta = eligible[eligible[region_col] == best_region].copy()

# Build species-wise splits within this region, preserving original PERCENTAGES.
# If the region has fewer total samples for a species than requested absolute counts,
#  downscale counts but keep the same train/test fraction.
filtered = []
for base, (n_train_req, n_test_req) in TARGET_SPECIES_BASE.items():
    matches = region_meta[region_meta["species"].str.startswith(base)]
    matches = shuffle(matches, random_state=RANDOM_STATE)

    total_req = n_train_req + n_test_req
    p_train = compute_train_fraction(n_train_req, n_test_req)

    if matches.empty:
        print(f"[Warn][{best_region}] No samples for species '{base}'. Skipping.")
        continue

    # Take as many as available, up to the requested total
    take_n = min(len(matches), total_req)
    subset = matches.iloc[:take_n].copy()

    # Compute train/test counts preserving the original percentage
    n_train = int(round(p_train * take_n))
    n_test = take_n - n_train
    if n_train == 0 and take_n > 0:
        n_train, n_test = 1, take_n - 1  # ensure non-empty train if possible

    subset["target_species"] = base
    subset["split"] = ["train"] * n_train + ["test"] * n_test
    filtered.append(subset)

    if len(matches) < total_req:
        print(f"[Info][{best_region}] Downscaled '{base}': requested {total_req}, available {len(matches)} -> "
              f"train {n_train}, test {n_test} (kept train% ~ {p_train*100:.1f}%)")
    else:
        print(f"[Info][{best_region}] Using requested counts for '{base}': train {n_train_req}, test {n_test_req}")

if not filtered:
    raise ValueError(f"No species samples found in region '{best_region}' after filtering.")

final_df = pd.concat(filtered, ignore_index=True)

# Encode labels
le = LabelEncoder()
final_df["label"] = le.fit_transform(final_df["target_species"])

# Split frames
train_df = final_df[final_df["split"] == "train"]
test_df = final_df[final_df["split"] == "test"]

print(f"[Summary] Region-based dataset ({best_region}): {len(train_df)} train, {len(test_df)} test samples")

# ==== DATALOADERS ====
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
patience =7  # early stop initiate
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
    if len(np.unique(y_true_arr)) > 1:
        y_true_bin = label_binarize(y_true_arr, classes=np.arange(model.fc2.out_features))
        try:
            micro_roc = roc_auc_score(y_true_bin, y_prob_arr, average='micro', multi_class='ovr')
        except Exception:
            micro_roc = 0.0
    else:
        micro_roc = 0.0  # AUC undefined if only one class present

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
os.makedirs("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/regionSpecific_bcnnoutput", exist_ok=True)
torch.save(best_model, "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/regionSpecific_bcnnoutput/best_bcnn_model.pt")  # model weights
train_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/regionSpecific_bcnnoutput/train_split.csv", index=False)
test_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/regionSpecific_bcnnoutput/test_split.csv", index=False)
print("Saved model and data splits.")

# ==== EVALUATE ====
model.eval()
y_true, y_prob = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        out = F.softmax(model(xb), dim=1)
        y_true.extend(yb.tolist())
        y_prob.extend(out.tolist())

y_pred = [np.argmax(p) for p in y_prob] if y_prob else []
accuracy = accuracy_score(y_true, y_pred) if y_pred else 0.0
print(f"\n Overall Accuracy: {accuracy:.3f}")

present_labels = sorted(np.unique(y_true + y_pred)) if y_pred else []
present_names = [le.classes_[i] for i in present_labels] if present_labels else []
print("\nClassification Report:")
if present_labels:
    print(classification_report(y_true, y_pred, labels=present_labels, target_names=present_names, digits=3))
else:
    print("Not enough test predictions to generate a classification report.")

conf_matrix = confusion_matrix(y_true, y_pred) if y_pred else np.zeros((len(le.classes_), len(le.classes_)), dtype=int)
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
species_info = {k: (v[0], v[1]) for k, v in TARGET_SPECIES_BASE.items()}
species_list = le.classes_
n_classes = len(species_list)
y_true_arr = np.array(y_true) if y_true else np.array([])
y_prob_arr = np.array(y_prob) if y_prob else np.empty((0, n_classes))
results = []
total_test_samples = len(y_true)

for i, sp in enumerate(species_list):
    if total_test_samples > 0:
        mask = (y_true_arr == i).astype(int)
        try:
            roc = roc_auc_score(mask, y_prob_arr[:, i]) if np.any(mask) and np.any(1 - mask) else np.nan
            pr = average_precision_score(mask, y_prob_arr[:, i]) if np.any(mask) else np.nan
        except Exception:
            roc, pr = np.nan, np.nan
        # prevalence computed on actual region test set
        prevalence = int(round(100 * np.sum(mask) / total_test_samples))
    else:
        roc, pr, prevalence = np.nan, np.nan, 0

    # Report the requested counts for reference; actual region counts may be downscaled
    req_train, req_test = species_info.get(sp, (0, 0))
    results.append({
        'Species': sp,
        'ROC AUC': f"{roc * 100:.1f}" if not np.isnan(roc) else "N/A",
        'PR AUC': f"{pr * 100:.1f}" if not np.isnan(pr) else "N/A",
        'Train (Test) Requested': f"{req_train} ({req_test})",
        'Region Test Prevalence': f"{prevalence}%"
    })

df_results = pd.DataFrame(results)
print("\n=== NeurIPS-Style Per-Class ROC and PR AUC (Region-Restricted) ===")
print(df_results.to_string(index=False))

# ==== MICRO + WEIGHTED ROC/PR AUC ====
if total_test_samples > 0 and n_classes > 1:
    try:
        y_true_bin = label_binarize(y_true_arr, classes=np.arange(n_classes))
        weighted_roc = roc_auc_score(y_true_bin, y_prob_arr, average='weighted', multi_class='ovr')
        weighted_pr = average_precision_score(y_true_bin, y_prob_arr, average='weighted')
        micro_roc = roc_auc_score(y_true_bin, y_prob_arr, average='micro', multi_class='ovr')
        micro_pr = average_precision_score(y_true_bin, y_prob_arr, average='micro')
        print(f"\nWeighted ROC AUC: {weighted_roc*100:.2f} | Weighted PR AUC: {weighted_pr*100:.2f}")
        print(f"Micro ROC AUC:    {micro_roc*100:.2f} | Micro PR AUC:    {micro_pr*100:.2f}")
    except Exception as e:
        print(f"Error computing AUCs: {e}")
else:
    print("\nNot enough test data or classes to compute micro/weighted AUCs.")
