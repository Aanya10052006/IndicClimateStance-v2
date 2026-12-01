"""Reproduce the multilingual DistilBERT Experiment 5 training configuration."""
import argparse
import csv
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

MODEL = "distilbert/distilbert-base-multilingual-cased"
LABELS = {"AGAINST": 0, "FAVOR": 1, "NONE": 2}


def load(path, tokenizer, shuffle):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    tokens = tokenizer(
        [row["text"] for row in rows], max_length=128, truncation=True,
        padding="max_length", return_tensors="pt",
    )
    labels = torch.tensor([LABELS[row["label"]] for row in rows])
    dataset = TensorDataset(tokens["input_ids"], tokens["attention_mask"], labels)
    return DataLoader(dataset, batch_size=8, shuffle=shuffle), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/distilbert"))
    args = parser.parse_args()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3, label2id=LABELS, id2label={i: label for label, i in LABELS.items()},
    ).to(device)
    train, labels = load(args.data / "train.csv", tokenizer, True)
    validation, _ = load(args.data / "validation.csv", tokenizer, False)
    counts = torch.bincount(labels, minlength=3)
    if (counts == 0).any():
        parser.error("Every stance class must have at least one training example.")
    loss_fn = torch.nn.CrossEntropyLoss(weight=(len(labels) / (3 * counts)).sqrt().to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, 40, 10 * len(train))
    best = -1.0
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
        if score > best:
            best = score
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)


if __name__ == "__main__":
    main()
