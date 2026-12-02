"""Translate a labeled English validation split into aligned Hindi and Bengali rows."""
import argparse
import csv
from pathlib import Path

LANGUAGES = {"Hindi": "hin_Deva", "Bengali": "ben_Beng"}
LABELS = {"AGAINST", "FAVOR", "NONE"}


def read_source(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = set()
    for row in rows:
        identifier = row["ID"].strip()
        label = row["Stance"].strip().upper().replace("FAVOUR", "FAVOR")
        if not identifier or identifier in ids or not row["Tweet"].strip() or label not in LABELS:
            raise ValueError(f"Invalid source record {identifier!r}")
        ids.add(identifier)
        row.update(ID=identifier, Stance=label)
    if not rows:
        raise ValueError("Validation source is empty")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/validation_translated.csv"))
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("Source and output must differ.")
    rows = read_source(args.source)

    import torch
    from IndicTransToolkit import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "ai4bharat/indictrans2-en-indic-1B"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=dtype,
    ).to(device).eval()
    processor = IndicProcessor(inference=True)
    output = []
    for language, code in LANGUAGES.items():
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            prepared = processor.preprocess_batch(
                [row["Tweet"] for row in batch], src_lang="eng_Latn", tgt_lang=code,
            )
            inputs = tokenizer(prepared, truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, num_beams=5, max_new_tokens=256)
            translated = processor.postprocess_batch(
                tokenizer.batch_decode(tokens, skip_special_tokens=True), lang=code,
            )
            if len(translated) != len(batch) or any(not text.strip() for text in translated):
                raise ValueError(f"Incomplete {language} translation at source row {start + 2}")
            for row, text in zip(batch, translated, strict=True):
                output.append((row["ID"], row["Target"], row["Tweet"], row["Stance"], language, text))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ID", "Target", "Source_Tweet", "Stance", "Language", "Translated_Tweet"])
        writer.writerows(output)
    print(f"Wrote {len(output)} translations from {len(rows)} unique source IDs.")


if __name__ == "__main__":
    main()
