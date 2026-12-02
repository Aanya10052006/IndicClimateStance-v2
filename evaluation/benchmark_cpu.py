"""Compare stance candidates on held-out source groups and English checks."""
import argparse
import csv
import json
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

LABELS = ("AGAINST", "FAVOR", "NONE")
CANDIDATES = ("unbalanced", "class_weighted", "oversampled")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def label(text):
    value = text.strip().upper().replace("FAVOUR", "FAVOR")
    if value not in LABELS:
        raise ValueError(f"Unsupported stance {text!r}")
    return value


def examples(rows):
    return np.asarray([row["Translated_Tweet"] for row in rows])


def fit(texts, labels, strategy):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)
    matrix = vectorizer.fit_transform(texts)
    indices = np.arange(len(labels))
    if strategy == "oversampled":
        rare = indices[labels == "AGAINST"]
        extra = max(0, int(sum(labels == "FAVOR")) - len(rare))
        indices = np.r_[indices, np.random.default_rng(42).choice(rare, extra, replace=True)]
    classifier = LogisticRegression(
        max_iter=1000, class_weight="balanced" if strategy == "class_weighted" else None,
    )
    classifier.fit(matrix[indices], labels[indices])
    return lambda texts: classifier.predict(vectorizer.transform(texts))


def metrics(gold, predicted):
    return {
        "report": classification_report(
            gold, predicted, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(gold, predicted, labels=LABELS).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir
    rows = read(root / "leakage_controlled_train.csv")
    known_ids = {row["ID"] for row in rows}
    validation = read(root / "validation_source.csv")
    validation_ids = {row["ID"] for row in validation}
    original_training = {row["ID"]: row for row in read(root / "train.csv")}
    extra = []
    for row in read(root / "hindi_translated.csv"):
        identifier = row["ID"]
        if identifier in known_ids:
            continue
        source = original_training.get(identifier)
        if (
            source and identifier not in validation_ids and row["Language"] == "Hindi"
            and normalize(source["Tweet"]) == normalize(row["Source_Tweet"])
            and label(source["Stance"]) == label(row["Stance"])
        ):
            extra.append(row)
            known_ids.add(identifier)
    rows += extra
    excluded = [row["ID"] for row in rows if not normalize(row["Source_Tweet"]) or not normalize(row["Translated_Tweet"])]
    rows = [row for row in rows if row["ID"] not in excluded]
    holdout_text = {normalize(row["Tweet"]) for row in validation}
    if known_ids & validation_ids or {normalize(row["Source_Tweet"]) for row in rows} & holdout_text:
        raise ValueError("Training overlaps the SemEval validation split")
    if len({row["ID"] for row in rows}) != len(rows):
        raise ValueError("Expected unique source IDs in the translated training set")
    source_groups = np.array([normalize(row["Source_Tweet"]) for row in rows])
    if any(not group or not normalize(row["Translated_Tweet"]) for group, row in zip(source_groups, rows)):
        raise ValueError("Missing source or translated text")
    texts, gold = examples(rows), np.array([label(row["Stance"]) for row in rows])
    languages = np.array([row["Language"] for row in rows])
    # Keep identical normalized source texts together and stratify by language and stance.
    strata = np.array([f"{language}:{stance}" for language, stance in zip(languages, gold)])
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(texts, strata, source_groups))
    comments = read(root / "english_final_adjudicated.csv")
    english_training = np.r_[texts, [row["Source_Tweet"] for row in rows]]
    results = {
        "label_order": LABELS,
        "additional_hindi_ids": [row["ID"] for row in extra],
        "excluded_blank_ids": excluded,
        "training_counts": {
            language: {value: int(sum((languages == language) & (gold == value))) for value in LABELS}
            for language in sorted(set(languages))
        },
        "english_fit_uses_source_and_translation": True,
        "candidates": {},
    }
    for strategy in CANDIDATES:
        predictions = np.empty_like(gold)
        for train, test in folds:
            if set(source_groups[train]) & set(source_groups[test]):
                raise ValueError("Cross-validation source overlap")
            if {normalize(text) for text in texts[train]} & {normalize(text) for text in texts[test]}:
                raise ValueError("Cross-validation translated text overlap")
            predict = fit(texts[train], gold[train], strategy)
            predictions[test] = predict(texts[test])
        report = {
            language: metrics(gold[languages == language], predictions[languages == language])
            for language in sorted(set(languages))
        }
        predict = fit(english_training, np.tile(gold, 2), strategy)
        for name, dataset, text_field, label_field in (
            ("SemEval English validation", validation, "Tweet", "Stance"),
            ("Adjudicated English comments", comments, "text", "final_stance"),
        ):
            report[name] = metrics(
                [label(row[label_field]) for row in dataset],
                predict([row[text_field] for row in dataset]),
            )
        results["candidates"][strategy] = report
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
