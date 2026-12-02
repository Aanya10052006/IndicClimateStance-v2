"""Reproduce the multilingual DistilBERT Experiment 5 training configuration."""
import argparse
import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from checkpoint_gate import LANGUAGES, against_by_language, eligible

MODEL = "distilbert/distilbert-base-multilingual-cased"
LABELS = {"AGAINST": 0, "FAVOR": 1, "NONE": 2}


def load(path, tokenizer):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    tokens = tokenizer(
        [row["text"] for row in rows], max_length=128, truncation=True,
        padding="max_length", return_tensors="pt",
    )
    labels = torch.tensor([LABELS[row["label"]] for row in rows])
    dataset = TensorDataset(tokens["input_ids"], tokens["attention_mask"], labels)
    return dataset, labels, [row["Language"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/distilbert"))
    parser.add_argument("--balance", choices=["weighted-loss", "sampler"], default="weighted-loss")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose a fresh checkpoint output directory.")
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3, label2id=LABELS, id2label={i: label for label, i in LABELS.items()},
    ).to(device)
    train_data, labels, _ = load(args.data / "train.csv", tokenizer)
    validation_data, validation_labels, validation_languages = load(args.data / "validation.csv", tokenizer)
    if any(not any(lang == required and gold == LABELS["AGAINST"]
                   for lang, gold in zip(validation_languages, validation_labels.tolist(), strict=True))
           for required in LANGUAGES):
        parser.error("Validation requires labeled Against examples in Hindi and Bengali.")
    validation = DataLoader(validation_data, batch_size=8)
    counts = torch.bincount(labels, minlength=3)
    if (counts == 0).any():
        parser.error("Every stance class must have at least one training example.")
    sampler = None
    class_weights = (len(labels) / (3 * counts)).sqrt().to(device)
    if args.balance == "sampler":
        sampler = WeightedRandomSampler(
            counts.double().reciprocal()[labels], num_samples=len(labels), replacement=True,
            generator=torch.Generator().manual_seed(42),
        )
        class_weights = None
    train = DataLoader(train_data, batch_size=8, sampler=sampler, shuffle=sampler is None)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, 40, 10 * len(train))
    best = -1.0
    history = []
    for epoch in range(10):
        model.train()
        for ids, mask, gold in train:
            optimizer.zero_grad()
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss_fn(logits, gold.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        model.eval()
        actual, predicted = [], []
        with torch.inference_mode():
            for ids, mask, gold in validation:
                result = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
                predicted.extend(result.argmax(1).cpu().tolist())
                actual.extend(gold.tolist())
        score = f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0)
        print(f"Epoch {epoch + 1}/10, validation macro F1 {score:.4f}")
        summary = against_by_language(validation_languages, actual, predicted)
        passes = eligible(summary)
        history.append({"epoch": epoch + 1, "macro_f1": score,
                        "against_by_language": summary, "eligible": passes})
        print(json.dumps(history[-1]))
        if passes and score > best:
            best = score
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)
            report = classification_report(
                actual, predicted, labels=list(LABELS.values()), target_names=list(LABELS),
                output_dict=True, zero_division=0,
            )
            metrics = {
                "epoch": epoch + 1,
                "balance": args.balance,
                "rows": len(actual),
                "accuracy": accuracy_score(actual, predicted),
                "macro_f1": score,
                "class_report": report,
                "against_by_language": summary,
                "confusion_matrix": confusion_matrix(actual, predicted, labels=list(LABELS.values())).tolist(),
            }
            (args.out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation_history.json").write_text(json.dumps(history, indent=2) + "\n")
    if best < 0:
        parser.exit(1, "No checkpoint detected Against in both languages. See validation_history.json.\n")


if __name__ == "__main__":
    main()
