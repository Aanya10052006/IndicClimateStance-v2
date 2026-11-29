
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

df = pd.read_csv(DATA_DIR / "train.csv")

hindi_df, bengali_df = train_test_split(
    df,
    test_size=0.50,
    random_state=42,
    stratify=df["Stance"]
)

hindi_df = hindi_df.copy()
bengali_df = bengali_df.copy()

hindi_df["Language"] = "Hindi"
bengali_df["Language"] = "Bengali"

hindi_df.to_csv(
    DATA_DIR / "hindi_source.csv",
    index=False,
    encoding="utf-8"
)

bengali_df.to_csv(
    DATA_DIR / "bengali_source.csv",
    index=False,
    encoding="utf-8"
)

assert len(hindi_df) == 158
assert len(bengali_df) == 158
assert set(hindi_df["ID"]).isdisjoint(set(bengali_df["ID"]))

print("HINDI SOURCE DATA")
print("Total:", len(hindi_df))
print(hindi_df["Stance"].value_counts())

print("\nBENGALI SOURCE DATA")
print("Total:", len(bengali_df))
print(bengali_df["Stance"].value_counts())

print("\nLanguage allocation completed successfully!")