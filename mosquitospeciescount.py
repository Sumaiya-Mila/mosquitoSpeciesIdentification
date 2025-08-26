import os
import pandas as pd
from collections import defaultdict

# === CONFIG ===
METADATA_PATH = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/neurips_2021_zenodo_0_0_1.csv"
AUDIO_FOLDER = "/Users/mila.s/Downloads/Research/mosquito bait/HumBugDB-master/data/humbugdb_neurips_2021_1"

# Load metadata
metadata = pd.read_csv(METADATA_PATH)
metadata["species"] = metadata["species"].str.lower().str.strip()

# Get list of all .wav files in audio folder
wav_files = set(f[:-4] for f in os.listdir(AUDIO_FOLDER) if f.endswith(".wav"))

# Count available .wav files per species
species_wav_count = defaultdict(int)

for _, row in metadata.iterrows():
    species = row["species"]
    file_id = str(row["id"])
    if file_id in wav_files:
        species_wav_count[species] += 1

# Convert to DataFrame and print
df_counts = pd.DataFrame(list(species_wav_count.items()), columns=["Species", "Available .wav Files"])
df_counts = df_counts.sort_values(by="Available .wav Files", ascending=False)
print(df_counts.to_string(index=False))
