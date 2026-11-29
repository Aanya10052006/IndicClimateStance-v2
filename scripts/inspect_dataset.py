
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

files = {
    "TRAINING": RAW_DIR / "semeval_train.txt",
    "TESTING": RAW_DIR / "semeval_test.txt"
}

for name, path in files.items():
    print(f"\n{'=' * 50}")
    print(f"{name} DATASET")
    print("=" * 50)

    try:
        df = pd.read_csv(
            path,
            sep="\t",
            encoding="cp1252" if name == "TRAINING" else "utf-8-sig",
            dtype=str
        )

        df.columns = df.columns.str.strip()

        print("\nColumns:", df.columns.tolist())
        print("Total records:", len(df))

        required = {"ID", "Target", "Tweet", "Stance"}
        if not required.issubset(df.columns):
            print("ERROR: Missing required columns")
            continue

        print("\nTarget distribution:")
        print(df["Target"].value_counts(dropna=False))

        print("\nStance distribution:")
        print(df["Stance"].value_counts(dropna=False))

        climate = df[
            df["Target"].str.strip().str.casefold()
            == "climate change is a real concern"
        ]

        print("\nClimate-change records:", len(climate))

        print("\nClimate stance distribution:")
        print(climate["Stance"].value_counts(dropna=False))

        print("\nMissing values:")
        print(df[list(required)].isna().sum())

    except Exception as e:
        print("ERROR:", e)