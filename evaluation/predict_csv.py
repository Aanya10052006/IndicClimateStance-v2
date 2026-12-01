"""Generate the professor's prediction CSV using the original trained ONNX model."""
import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LABELS = ("AGAINST", "FAVOR", "NONE")


def load_rows(path, expected_rows):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != ["Id", "text"]:
            raise ValueError("Expected CSV header Id,text")
        rows = list(reader)
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(rows)}")
    ids = set()
    for line, row in enumerate(rows, 2):
        if None in row or row["Id"] is None or row["text"] is None:
            raise ValueError(f"Malformed CSV row {line}")
        identifier = row["Id"]
        if not identifier.strip() or identifier in ids:
            raise ValueError(f"Blank or duplicate ID on row {line}")
        ids.add(identifier)
        if not row["text"].strip():
            raise ValueError(f"Blank text on row {line}")
    return rows


def predict(rows, model_dir, labels):
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if tuple(config["id2label"][str(i)] for i in range(3)) != LABELS:
        raise ValueError("Unexpected model label mapping")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(length=128, pad_id=config["pad_token_id"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        tokens = tokenizer.encode_batch([row["text"].strip() for row in batch])
        logits = session.run(["logits"], {
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": np.asarray([token.attention_mask for token in tokens], dtype=np.int64),
        })[0]
        if logits.shape != (len(batch), len(labels)) or not np.isfinite(logits).all():
            raise ValueError("Unexpected model output")
        for row, index in zip(batch, logits.argmax(axis=1), strict=True):
            yield row["Id"], labels[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("input.csv"))
    parser.add_argument("--group-id", required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--expected-rows", type=int, default=1000)
    parser.add_argument("--labels", nargs=3, default=LABELS, metavar=("AGAINST", "FAVOR", "NONE"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.group_id):
        parser.error("Group ID must use letters, digits, underscores, or hyphens.")
    if args.expected_rows < 1 or len(set(args.labels)) != 3 or not all(x.strip() for x in args.labels):
        parser.error("Provide a positive row count and three distinct, nonblank label strings.")
    target = Path(f"output_{args.group_id}.csv")
    if args.input.resolve() == target.resolve():
        parser.error("Input and output must be different files.")
    temp = None
    try:
        rows = load_rows(args.input, args.expected_rows)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=target.parent, delete=False) as file:
            temp = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(["Id", "label"])
            writer.writerows(predict(rows, args.model_dir, args.labels))
        temp.replace(target)
    except (OSError, KeyError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Wrote {len(rows)} predictions to {target}")


if __name__ == "__main__":
    main()
