#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 18:58:12 2025

@author: mila.s
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized BCNN replication from NeurIPS 2021 paper.
Now supports region-scoped train/test splits while preserving the original per-class percentages.

Additions:
- REGION_SELECTION_MODE: "dynamic" (auto-pick best region) or "static"
- what is new here is that, i am not letting the code auto pick ifakara; making it pick a different region
- STATIC_REGION_NAME: used when REGION_SELECTION_MODE == "static"
- Optional scaling of per-class counts to preserve global percentages if a region has fewer samples.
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

# === Compat & warnings ===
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

# === Region selection ===
# "dynamic": choose the single best region (by 'place' first, then district/province/country) that maximizes
# availability for the 8 target classes. "static": filter to STATIC_REGION_NAME (substring match).
REGION_SELECTION_MODE = "static"   # "dynamic" or "static"
STATIC_REGION_NAME = "Oxford Zoology"     # e.g., "kilombero", "oxford", "atlanta", "kasetsart", etc. (case-insensitive)

# If True, we will scale the original required per-class totals down uniformly if the chosen region
# has fewer samples than the original fixed counts. This preserves the original percentages.
SCALE_TO_REGION_AVAILABILITY = True

# ==== ORIGINAL TARGET DISTRIBUTION (from NeurIPS split) ====
# Dict maps canonical species base name -> (train_count, test_count) from overall dataset split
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
        if spec.shape[1] <= 1:
            return spec
        t = np.random.randint(0, max(1, T))
        if t == 0 or spec.shape[1] - t <= 0:
            return spec
        t0 = np.random.randint(0, spec.shape[1] - t)
        spec[:, t0:t0 + t] = 0
        return spec

# ==== REGION HELPERS (Minimal additions) ====
REGION_COLUMNS = ["place", "district", "province", "country"]

def normalize_text_col(s):
    if pd.isna(s):
        return ""
    return str(s).strip().lower()

def add_region_key(df):
    """Create a 'region_key' for dynamic ranking: prioritize 'place' if present, else district, province, then country."""
    for c in REGION_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    # Choose first non-empty among [place, district, province, country]
    df["region_key"] = df.apply(
        lambda r: next((normalize_text_col(r[c]) for c in REGION_COLUMNS if normalize_text_col(r[c]) != ""), ""), axis=1
    )
    return df

def filter_static_region(df, region_name):
    """Substring match across region columns."""
    rn = region_name.strip().lower()
    mask = False
    for c in REGION_COLUMNS:
        if c not in df.columns:
            continue
        mask = mask | df[c].fillna("").str.lower().str.contains(rn, na=False)
    return df[mask].copy()

def pick_best_region(df, species_bases):
    """
    Dynamically pick a single region (by region_key) with maximum total availability
    for rows whose species starts with any of species_bases.
    """
    df = add_region_key(df)
    # restrict to target species bases
    mask_any = False
    for base in species_bases:
        mask_any = mask_any | df["species"].str.startswith(base)
    sub = df[mask_any].copy()
    if sub.empty:
        return None  # nothing to pick
    # Count available samples per region
    counts = sub.groupby("region_key")["id"].count().sort_values(ascending=False)
    best_region = counts.index[0]
    return best_region

def compute_scaled_targets(region_df, target_base_counts, keep_percentages=True):
    """
    Per-class safe scaling: preserve each species' train:test ratio,
    cap by that species' availability. Does NOT use a global scale
    that can collapse to zero when a species is missing.
    """
    scaled = {}
    for base, (n_tr, n_te) in target_base_counts.items():
        total_req = n_tr + n_te
        matches = region_df[region_df["species"].str.startswith(base)]
        avail = len(matches)

        if avail == 0 or total_req == 0:
            scaled[base] = (0, 0)
            continue

        if keep_percentages:
            # keep original train:test fraction within what's available
            p_train = n_tr / total_req
            use_total = min(total_req, avail)   # cap per-class
            tr = int(round(p_train * use_total))
            te = use_total - tr
        else:
            # same behavior as above; included for completeness
            use_total = min(total_req, avail)
            p_train = n_tr / total_req
            tr = int(round(p_train * use_total))
            te = use_total - tr

        # Ensure at least 1 sample in train if possible
        if tr == 0 and use_total > 0:
            tr = 1
            te = max(0, use_total - 1)

        scaled[base] = (tr, te)

    return scaled


# ==== LOAD DATA ====
metadata = pd.read_csv(METADATA_PATH)

# Normalize metadata columns used downstream
for c in ["species", "id"] + REGION_COLUMNS:
    if c not in metadata.columns:
        # if missing, create empty columns where needed
        metadata[c] = "" if c != "id" else np.nan

metadata["species"] = metadata["species"].astype(str).str.lower().str.strip()
# Keep rows with species, and only ids with .wav present
metadata = metadata[metadata["species"].notna()]
wav_ids = {os.path.splitext(f)[0] for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav")}
metadata = metadata[metadata["id"].astype(str).isin(wav_ids)].copy()

# Lowercase region text for easier matching
for c in REGION_COLUMNS:
    metadata[c] = metadata[c].apply(normalize_text_col)

# === REGION FILTERING (new) ===
species_bases = list(TARGET_SPECIES_BASE.keys())

if REGION_SELECTION_MODE.lower() == "static":
    region_df = filter_static_region(metadata, STATIC_REGION_NAME)
    chosen_region_desc = STATIC_REGION_NAME
    if region_df.empty:
        raise ValueError(f"No rows matched static region name '{STATIC_REGION_NAME}'. Try a different name.")
else:
    best_key = pick_best_region(metadata, species_bases)
    if not best_key or best_key.strip() == "":
        raise ValueError("Dynamic region selection failed (no suitable region_key found for target species).")
    chosen_region_desc = best_key
    # filter to rows with region_key == best_key
    md_with_key = add_region_key(metadata)
    region_df = md_with_key[md_with_key["region_key"] == best_key].copy()

print(f"\n[Region Selection] Using region: '{chosen_region_desc}'")
print(f"  Rows in region: {region_df.shape[0]} (unique wav ids: {region_df['id'].nunique()})")

# === ADJUST TARGET COUNTS TO REGION (if needed) ===
ADJUSTED_TARGETS = compute_scaled_targets(
    region_df=region_df,
    target_base_counts=TARGET_SPECIES_BASE,
    keep_percentages=SCALE_TO_REGION_AVAILABILITY
)

print("\n[Allocation] Per-class (train, test) counts to sample within this region:")
for k, v in ADJUSTED_TARGETS.items():
    tr, te = v
    print(f"  {k}: {tr} (train), {te} (test)  total={tr+te}")

# === BUILD SPLITS FROM REGION-RESTRICTED DATA (ONLY CHANGE MADE) ===
filtered = []
for base, (n_train, n_test) in ADJUSTED_TARGETS.items():
    # skip species with zero total allocation for this region
    if (n_train + n_test) <= 0:
        print(f"[Info] Skipping {base}: no allocated samples in this region.")
        continue

    matches = region_df[region_df["species"].str.startswith(base)]
    matches = shuffle(matches, random_state=42)

    # Option‑1 logic: use what’s available, keep original ratio
    avail = len(matches)
    req_total = n_train + n_test
    use_total = min(avail, req_total)

    if use_total == 0:
        print(f"[Info] Skipping {base}: zero availability in this region.")
        continue

    p_train = (n_train / req_total) if req_total > 0 else 0.75
    tr = int(round(p_train * use_total))
    te = use_total - tr

    # Make sure both folds get at least 1 if possible
    if tr == 0 and use_total > 1:
        tr, te = 1, use_total - 1
    elif te == 0 and use_total > 1:
        te, tr = 1, use_total - 1

    s = matches.iloc[:use_total].copy()
    s["target_species"] = base
    s["split"] = ["train"] * tr + ["test"] * te
    filtered.append(s)

    if avail < req_total:
        print(f"[Info] Downscaled {base}: requested={req_total}, available={avail} -> train={tr}, test={te}")

if not filtered:
    raise RuntimeError("No data selected after region filtering and allocation. Try a different region or disable scaling.")

final_df = pd.concat(filtered, ignore_index=True)
le = LabelEncoder()
final_df["label"] = le.fit_transform(final_df["target_species"])
train_df = final_df[final_df["split"] == "train"]
test_df = final_df[final_df["split"] == "test"]

print(f"\n[Final Split] train={len(train_df)} | test={len(test_df)} | classes={list(le.classes_)}")

# ==== DATA LOADERS ====
class_counts = train_df["target_species"].value_counts().to_dict()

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
    true_dist.fill_(smoothing / (pred.size(1) - 1) if pred.size(1) > 1 else 0.0)
    true_dist.scatter_(1, target.unsqueeze(1), confidence)
    return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))

best_roc = 0
epochs_no_improve = 0
patience = 7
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

    if len(y_true_val) == 0:
        print("No validation samples—skipping AUC this epoch.")
        continue

    y_true_arr = np.array(y_true_val)
    y_prob_arr = np.array(y_prob_val)
    # binarize on present classes
    y_true_bin = label_binarize(y_true_arr, classes=np.arange(model.fc2.out_features))
    try:
        micro_roc = roc_auc_score(y_true_bin, y_prob_arr, average='micro', multi_class='ovr')
    except Exception:
        micro_roc = 0.0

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

# === SAVE MODEL & SPLITS ===
os.makedirs("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/static_region_mybcnnoutput", exist_ok=True)
torch.save(best_model, "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/static_region_mybcnnoutput/best_bcnn_model.pt")  # model weights
train_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/static_region_mybcnnoutput/train_split.csv", index=False)
test_df.to_csv("/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/static_region_mybcnnoutput/test_split.csv", index=False)
print("Saved model and data splits.")

# ==== EVALUATE ====
model.eval()
y_true, y_prob = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        out = F.softmax(model(xb), dim=1)
        y_true.extend(yb.tolist())
        y_prob.extend(out.tolist())

if len(y_true) == 0:
    raise RuntimeError("No test samples available after region restriction.")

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
species_info = {k: (tr, te) for k, (tr, te) in ADJUSTED_TARGETS.items()}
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
    except Exception:
        roc, pr = np.nan, np.nan
    tr, te = species_info.get(sp, (0, 0))
    prevalence = int(round(100 * (te if total_test_samples > 0 else 0) / total_test_samples)) if total_test_samples > 0 else 0
    results.append({
        'Species': sp,
        'ROC AUC': f"{roc * 100:.1f}" if not np.isnan(roc) else "N/A",
        'PR AUC': f"{pr * 100:.1f}" if not np.isnan(pr) else "N/A",
        'Train (Test), Prevalence': f"{tr} ({te}), {prevalence}%"
    })

df_results = pd.DataFrame(results)
print("\n=== NeurIPS-Style Per-Class ROC and PR AUC (Region-Scoped) ===")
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
