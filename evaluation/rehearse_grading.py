"""Exercise the production CPU runner using private, temporary synthetic CSVs."""
import argparse
import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from predict_csv import LABELS

RUNNER = Path(__file__).with_name("predict_csv.py").resolve()
TEXTS = (
    "तापमान के आँकड़े, आज प्रकाशित हुए।",
    "জলবায়ু নিয়ে আজ আলোচনা হবে।",
    "एक कथन,\nदो पंक्तियाँ",
    "এই বিষয়ে আরও তথ্য চাই।",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="stance-rehearsal-") as tmp:
        path = Path(tmp)
        source = path / "input.csv"
        ids = [f"{1000 - i:05d}" for i in range(1000)]
        with source.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Id", "text"])
            writer.writerows((identifier, TEXTS[i % len(TEXTS)]) for i, identifier in enumerate(ids))

        def run(group):
            return subprocess.run(
                [sys.executable, str(RUNNER), "--group-id", group,
                 "--model-dir", str(args.model_dir.resolve())],
                cwd=path, capture_output=True, text=True,
            )

        outputs = []
        for group in ("smoke_a", "smoke_b"):
            start = time.perf_counter()
            completed = run(group)
            if completed.returncode:
                raise RuntimeError(completed.stderr)
            output = path / f"output_{group}.csv"
            with output.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file, strict=True)
                rows = list(reader)
                if (reader.fieldnames != ["Id", "label"]
                        or [row["Id"] for row in rows] != ids
                        or any(row["label"] not in LABELS for row in rows)):
                    raise ValueError("Unexpected output schema, IDs, or labels")
            outputs.append(output.read_bytes())
            print(f"{group}: verified 1,000 rows in {time.perf_counter() - start:.1f} s", flush=True)
        if outputs[0] != outputs[1]:
            raise ValueError("Repeated runs produced different output")
        malformed = [
            "Id,text\n001,a\n", "Id,wrong\n001,a\n",
            "Id,text\n001,a,b\n", 'Id,text\n001,"unfinished\n',
        ]
        malformed.extend(
            "Id,text\n" + "".join(f"{identifier},sample\n" for identifier in bad_ids)
            for bad_ids in ([ids[0], *ids[:-1]], ["", *ids[1:]])
        )
        for data in malformed:
            source.write_text(data, encoding="utf-8")
            if not run("invalid").returncode or (path / "output_invalid.csv").exists():
                raise ValueError("Invalid input was accepted or left an output")
        print("Byte-identical outputs. Six invalid inputs rejected without partial outputs.")


if __name__ == "__main__":
    main()
