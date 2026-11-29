
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "semeval_train.txt"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read original SemEval training data
df = pd.read_csv(
    INPUT_FILE,
    sep="\t",
    encoding="cp1252",
    dtype=str
)

df.columns = df.columns.str.strip()

# Keep only climate-change tweets
climate_df = df[
    df["Target"].str.strip()
    == "Climate Change is a Real Concern"
].copy()

# Standardize labels
climate_df["Stance"] = (
    climate_df["Stance"].str.strip().str.upper()
)

# Validate the dataset
assert len(climate_df) == 395, "Unexpected record count"
assert climate_df["ID"].is_unique, "Duplicate IDs found"
assert climate_df[["ID", "Tweet", "Stance"]].notna().all().all()
assert set(climate_df["Stance"]) == {
    "FAVOR", "AGAINST", "NONE"
}

# Save clean dataset
output_file = OUTPUT_DIR / "climate_train.csv"

climate_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8"
)

print("Dataset saved:", output_file)
print("Total climate tweets:", len(climate_df))
print("\nClass distribution:")
print(climate_df["Stance"].value_counts())
