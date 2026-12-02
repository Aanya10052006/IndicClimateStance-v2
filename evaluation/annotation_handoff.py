"""Prepare blind reviews, combine labels, and freeze a private evaluation."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from benchmark_cpu import normalize, read as read_data
from benchmark_encoder import fingerprint
from validate_annotations import INTAKE, LABELS, REVIEW, read

LANGUAGES = ("Hindi", "Bengali")
SHEET = ["id", "language", "text", "label"]
DECISION = ["id", "adjudicated", "rationale"]
SPLIT = ["source_group", "split"]
TARGET = 30
ROOT = Path(__file__).resolve().parent


def write(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, header)
        writer.writeheader()
        writer.writerows(rows)


def prepare(intake, out):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"reviewer_{i}.csv").exists() for i in (1, 2)):
        raise ValueError("Use a fresh directory for new reviewer sheets")
    for reviewer in (1, 2):
        write(out / f"reviewer_{reviewer}.csv", SHEET, (
            {**{key: row[key] for key in SHEET[:-1]}, "label": ""} for row in intake.values()
        ))


def combine(intake, first, second, decisions):
    reviews = [read(path, SHEET) for path in (first, second)]
    adjudications = read(decisions, DECISION) if decisions else {}
    if set(adjudications) - intake.keys() or any(set(sheet) != intake.keys() for sheet in reviews):
        raise ValueError("Reviewer IDs must match the intake and adjudication IDs must be known")
    for sheet in reviews:
        for identifier, row in sheet.items():
            if any(row[key] != intake[identifier][key] for key in ("language", "text")):
                raise ValueError(f"Reviewer sheet modified intake text or language for {identifier}")
    return [
        {"id": i, "reviewer_1": reviews[0][i]["label"], "reviewer_2": reviews[1][i]["label"],
         "adjudicated": adjudications.get(i, {}).get("adjudicated", ""),
         "rationale": adjudications.get(i, {}).get("rationale", "")}
        for i in intake
    ]


def split_assignments(path, intake):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != SPLIT:
            raise ValueError(f"Expected split fields {SPLIT}")
        groups = {}
        for row in reader:
            group, split = row["source_group"], row["split"]
            if None in row or not group or group != group.strip() or group in groups or split not in {"development", "evaluation"}:
                raise ValueError("Every source group must have exactly one valid split")
            groups[group] = split
    if set(groups) != {row["source_group"] for row in intake.values()}:
        raise ValueError("Split manifest must cover exactly the intake source groups")
    return groups


def audit(intake, groups, training):
    known = read_data(training)
    known_ids = {row["ID"].strip() for row in known}
    known_texts = {normalize(row[key]) for row in known for key in ("Source_Tweet", "Translated_Tweet")}
    for filename, key in (("train.csv", "Tweet"), ("validation_source.csv", "Tweet"),
                          ("english_final_adjudicated.csv", "text"), ("hindi_translated.csv", "Translated_Tweet")):
        for row in read_data(training.with_name(filename)):
            known_texts.add(normalize(row[key]))
            if row.get("Source_Tweet"):
                known_texts.add(normalize(row["Source_Tweet"]))
            if row.get("ID"):
                known_ids.add(row["ID"].strip())
    diagnostics = json.loads((ROOT / "docs/diagnostics.json").read_text(encoding="utf-8"))
    known_texts.update(normalize(row[2]) for row in diagnostics)
    known_texts.update(normalize(row["Translated_Tweet"]) for row in read_data(ROOT / "docs/nli-diagnostics.csv"))
    known_texts.update(normalize(row["text"]) for row in read_data(ROOT / "docs/synthetic-stance-training.csv"))
    seen = {}
    for identifier, row in intake.items():
        key = normalize(row["text"])
        group = row["source_group"]
        if not key or identifier.strip() in known_ids or group in known_ids or key in known_texts:
            raise ValueError(f"Missing text or overlap with known corpus/diagnostics for {identifier}")
        if key in seen and groups[seen[key]] != groups[group]:
            raise ValueError("A normalized duplicate crosses development and evaluation")
        if key in seen:
            raise ValueError("Remove exact normalized duplicates from intake before freezing")
        seen[key] = group


def counts(intake, reviews, resolved, groups):
    count = Counter()
    source_groups = {}
    resolved_ids = {r["id"] for r in resolved}
    for row in resolved:
        if groups[row["source_group"]] == "evaluation":
            key = (row["language"], row["label"])
            count[key] += 1
            source_groups.setdefault(key, set()).add(row["source_group"])
    unresolved = Counter()
    for r in reviews:
        row = intake[r["id"]]
        if r["id"] in resolved_ids or groups[row["source_group"]] != "evaluation":
            continue
        tentative = {r[key] for key in ("reviewer_1", "reviewer_2")} & LABELS
        unresolved[(row["language"], next(iter(tentative)) if len(tentative) == 1 else "UNASSIGNED")] += 1
    return [
        {"language": language, "label": label, "adjudicated": count[language, label],
         "unresolved": unresolved[language, label],
         "remaining": max(0, TARGET - count[language, label]) if label in LABELS else None,
         "source_groups": len(source_groups.get((language, label), ()))}
        for language in LANGUAGES for label in (*sorted(LABELS), "UNASSIGNED")
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("review-sheets", "freeze"):
        action = sub.add_parser(name)
        action.add_argument("intake", type=Path)
        action.add_argument("--out", type=Path, required=True)
    for name in ("reviewer-1", "reviewer-2", "splits", "training"):
        action.add_argument("--" + name, type=Path, required=True)
    action.add_argument("--decisions", type=Path)
    args = p.parse_args()
    intake = read(args.intake, INTAKE)
    if args.action == "review-sheets":
        prepare(intake, args.out)
        return
    groups = split_assignments(args.splits, intake)
    audit(intake, groups, args.training)
    reviews = combine(intake, args.reviewer_1, args.reviewer_2, args.decisions)
    with tempfile.TemporaryDirectory() as tmp:
        combined, result = Path(tmp) / "reviews.csv", Path(tmp) / "resolved.csv"
        write(combined, REVIEW, reviews)
        subprocess.run([sys.executable, str(ROOT / "validate_annotations.py"),
                        str(args.intake), str(combined), "--resolved-out", str(result)], check=True)
        resolved = list(read(result, INTAKE + REVIEW[1:] + ["label"]).values())
    selected = [row for row in resolved if groups[row["source_group"]] == "evaluation"]
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "reviews.csv", REVIEW, reviews)
    resolved_ids = {row["id"] for row in resolved}
    write(args.out / "unresolved.csv", INTAKE + REVIEW[1:] + ["split"], (
        {**intake[row["id"]], **row, "split": groups[intake[row["id"]]["source_group"]]}
        for row in reviews if row["id"] not in resolved_ids
    ))
    write(args.out / "splits.csv", SPLIT, (
        {"source_group": group, "split": groups[group]} for group in sorted(groups)
    ))
    write(args.out / "frozen.csv", INTAKE + REVIEW[1:] + ["label"], selected)
    summary = counts(intake, reviews, resolved, groups)
    manifest = {
        "frozen_sha256": fingerprint(args.out / "frozen.csv"),
        "split_sha256": fingerprint(args.out / "splits.csv"),
        "training_sha256": fingerprint(args.training),
        "counts": summary,
        "evaluation_groups": len({row["source_group"] for row in selected}),
        "intake_groups_by_split": dict(Counter(groups.values())),
        "pilot": any(row["remaining"] for row in summary),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
