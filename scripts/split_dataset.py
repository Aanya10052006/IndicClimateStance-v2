
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# Load verified climate dataset
df = pd.read_csv(DATA_DIR / "climate_train.csv")

# Stratified 80:20 split
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Stance"]
)

# Save both splits
train_df.to_csv(DATA_DIR / "train.csv", index=False)
val_df.to_csv(DATA_DIR / "validation.csv", index=False)

# Verify no overlap
assert set(train_df["ID"]).isdisjoint(set(val_df["ID"]))
assert len(train_df) + len(val_df) == len(df)

print("TRAINING SET")
print("Total:", len(train_df))
print(train_df["Stance"].value_counts())

print("\nVALIDATION SET")
print("Total:", len(val_df))
print(val_df["Stance"].value_counts())

print("\nFiles created:")
print(DATA_DIR / "train.csv")
print(DATA_DIR / "validation.csv")