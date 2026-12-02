"""Compare DistilBERT training strategies on fixed source-group folds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import sklearn
import torch
import transformers
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from checkpoint_gate import LANGUAGES

LABELS = ("AGAINST", "FAVOR", "NONE")
SEED = 42
CLAIMS = {
    "Hindi": "जलवायु परिवर्तन वास्तव में चिंता का विषय है।",
    "Bengali": "জলবায়ু পরিবর্তন সত্যিই উদ্বেগের বিষয়।",
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(gold, predicted):
    report = classification_report(
        gold, predicted, labels=range(3), target_names=LABELS,
        output_dict=True, zero_division=0,
    )
    return {"report": report, "matrix": confusion_matrix(gold, predicted, labels=range(3)).tolist()}


def summarize(indices, languages, labels, predictions):
    return {
        language: metrics(labels[selected], predictions[selected])
        for language in LANGUAGES if (selected := indices[languages[indices] == language]).size
    }


def fit(model, dataset, train, strategy, epochs, learning_rate):
    set_seed(SEED)
    targets = dataset.tensors[-1][train]
    counts = torch.bincount(targets, minlength=3)
    if (counts == 0).any():
        raise ValueError("Every training fold needs all three labels.")
    sampler = None
    if strategy == "sampler":
        sampler = WeightedRandomSampler(
            counts.double().reciprocal()[targets], len(train), replacement=True,
            generator=torch.Generator().manual_seed(SEED),
        )
    loader = DataLoader(torch.utils.data.Subset(dataset, train.tolist()), batch_size=8,
                        shuffle=sampler is None, sampler=sampler)
    weights = (len(train) / (3 * counts)).sqrt() if strategy == "weighted" else None
    loss = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
    )
    for _ in range(epochs):
        model.train()
        for *features, targets in loader:
            optimizer.zero_grad()
            loss(model(*features), targets).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


class FullModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        length = int(mask.sum(dim=1).max())
        return self.model(input_ids=ids[:, :length], attention_mask=mask[:, :length]).logits


def fresh_model(base):
    set_seed(SEED)
    return AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, num_labels=3,
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("frozen", "full"), default="frozen")
    parser.add_argument("--strategies", nargs="+", choices=("standard", "weighted", "sampler"),
                        default=("standard", "weighted"))
    parser.add_argument("--with-claim", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")
    torch.set_num_threads(args.threads)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if digest(args.data) != reference["data_sha256"]:
        raise ValueError("Data does not match the earlier benchmark.")
    with args.data.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    texts = [row["Translated_Tweet"].strip() for row in rows]
    groups = np.array([normalized(row["Source_Tweet"]) for row in rows])
    languages = np.array([row["Language"] for row in rows])
    labels = np.array([LABELS.index(row["Stance"]) for row in rows])
    strata = [f"{language}:{LABELS[label]}" for language, label in zip(languages, labels, strict=True)]
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(texts, strata, groups))
    manifest = [[rows[i]["ID"] for i in test] for _, test in folds]
    fold_hash = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    if fold_hash != reference["fold_manifest_sha256"]:
        raise ValueError("Fold manifest changed.")
    for train, test in folds:
        if set(groups[train]) & set(groups[test]) or (
            {normalized(texts[i]) for i in train} & {normalized(texts[i]) for i in test}
        ):
            raise ValueError("Train and test overlap.")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    claims = [CLAIMS[language] for language in languages] if args.with_claim else None
    tokens = tokenizer(
        texts, text_pair=claims, max_length=128,
        truncation="only_first" if claims else True,
        padding="max_length", return_tensors="pt",
    )
    ids, masks = tokens["input_ids"], tokens["attention_mask"]
    features = (ids, masks)
    if args.mode == "frozen":
        encoder = fresh_model(args.base).distilbert.eval()
        with torch.no_grad():
            features = (torch.cat([
                encoder(input_ids=batch_ids, attention_mask=batch_masks).last_hidden_state[:, 0].contiguous()
                for batch_ids, batch_masks in DataLoader(TensorDataset(ids, masks), batch_size=16)
            ]),)
        hidden_size = encoder.config.dim
        del encoder
    dataset = TensorDataset(*features, torch.tensor(labels))
    learning_rate = 3e-5 if args.mode == "full" else 1e-3
    report = {
        "mode": args.mode, "epochs": args.epochs, "seed": SEED, "threads": args.threads,
        "learning_rate": learning_rate, "fold_manifest_sha256": fold_hash,
        "data_sha256": reference["data_sha256"], "label_order": LABELS,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__},
        "base_hashes": {path.name: digest(path) for path in sorted(args.base.iterdir()) if path.is_file()},
        "claims": CLAIMS if args.with_claim else None,
        "strategies": {},
    }
    for strategy in args.strategies:
        predictions = np.full_like(labels, -1)
        fold_reports = []
        for fold, (train, test) in enumerate(folds, 1):
            set_seed(SEED)
            model = FullModel(fresh_model(args.base)) if args.mode == "full" else nn.Linear(hidden_size, 3)
            fit(model, dataset, train, strategy, args.epochs, learning_rate)
            model.eval()
            with torch.inference_mode():
                for start in range(0, len(test), 8):
                    indices = test[start:start + 8]
                    predictions[indices] = model(*(feature[indices] for feature in features)).argmax(1).numpy()
            fold_reports.append(summarize(test, languages, labels, predictions))
            print(f"{strategy} fold {fold}/3 complete", flush=True)
        report["strategies"][strategy] = {
            "folds": fold_reports,
            "pooled": summarize(np.arange(len(rows)), languages, labels, predictions),
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
