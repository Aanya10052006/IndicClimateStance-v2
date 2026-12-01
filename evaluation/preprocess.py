"""Normalize the existing translated splits and check source-ID leakage."""
import argparse
import csv
from pathlib import Path

LABELS = {"AGAINST", "FAVOR", "NONE"}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = []
    keys = set()
    source_labels = {}
    for row in rows:
        label = row["Stance"].strip().upper().replace("FAVOUR", "FAVOR")
        source, language, text = (row[key].strip() for key in ("ID", "Language", "Translated_Tweet"))
        key = (source, language)
        if label not in LABELS or not all((source, language, text)) or key in keys:
            raise ValueError(f"{path}: invalid or duplicate translated record {key}")
        if source_labels.setdefault(source, label) != label:
            raise ValueError(f"{path}: inconsistent labels for source ID {source}")
        keys.add(key)
        result.append({"ID": source, "Language": language, "text": text, "label": label})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    train, validation = load(args.train), load(args.validation)
    if {r["ID"] for r in train} & {r["ID"] for r in validation}:
        parser.error("Training and validation have overlapping source IDs.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, ["ID", "Language", "text", "label"])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
