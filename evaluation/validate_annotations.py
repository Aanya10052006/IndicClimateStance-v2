"""Audit private intake and preserve independent decisions through adjudication."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

INTAKE = ["id", "source_group", "language", "text", "provenance", "reuse_terms"]
REVIEW = ["id", "reviewer_1", "reviewer_2", "adjudicated", "rationale"]
LABELS = {"AGAINST", "FAVOR", "NONE"}


def read(path, header):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != header:
            raise ValueError(f"Expected fields {header}")
        rows = {}
        for row in reader:
            if None in row or None in row.values() or not row["id"].strip() or row["id"] in rows:
                raise ValueError(f"Malformed row or blank/duplicate ID at line {reader.line_num}")
            rows[row["id"]] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("--resolved-out", type=Path)
    args = parser.parse_args()
    if args.resolved_out and args.resolved_out.resolve() in {args.intake.resolve(), args.reviews.resolve()}:
        parser.error("Output must differ from both inputs.")
    intake, reviews = read(args.intake, INTAKE), read(args.reviews, REVIEW)
    if reviews.keys() - intake.keys():
        raise ValueError("Reviews contain unknown IDs")
    counts, resolved = Counter(), []
    for identifier, row in intake.items():
        if row["language"] not in {"Hindi", "Bengali"} or not all(value.strip() for value in row.values()):
            raise ValueError("Each intake row requires language, provenance, reuse terms and text")
        review = reviews.get(identifier, dict.fromkeys(REVIEW, ""))
        a, b, decision, reason = (review[key].strip() for key in REVIEW[1:])
        if not {a, b} <= LABELS | {"", "UNRESOLVED"} or decision not in LABELS | {"", "UNRESOLVED"}:
            raise ValueError("Unsupported stance")
        if a and b and a != b:
            counts["reviewer_disagreement"] += 1
        if decision in LABELS:
            if not a or not b or not reason:
                raise ValueError("Adjudication requires two recorded reviews and a rationale")
            final = decision
        elif not decision and a == b and a in LABELS:
            final = a
        else:
            counts["unresolved"] += 1
            continue
        counts["resolved"] += 1
        resolved.append({**row, **{key: review[key] for key in REVIEW[1:]}, "label": final})
    if args.resolved_out:
        with args.resolved_out.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, INTAKE + REVIEW[1:] + ["label"])
            writer.writeheader()
            writer.writerows(resolved)
    print(json.dumps({key: counts[key] for key in ("resolved", "unresolved", "reviewer_disagreement")}))


if __name__ == "__main__":
    main()
