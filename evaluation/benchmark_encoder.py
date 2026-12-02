"""Compare frozen multilingual encoder heads and audit the current grading model."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from tokenizers import Tokenizer

from benchmark_cpu import LABELS, metrics, normalize, read
from predict_csv import predict as grading_predict

REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def embed(texts, model_dir, cache):
    model = model_dir / "model.onnx"
    tokenizer_file = model_dir / "tokenizer.json"
    identity = {
        "model": MODEL, "revision": REVISION,
        "onnx_sha256": fingerprint(model), "tokenizer_sha256": fingerprint(tokenizer_file),
    }
    key = hashlib.sha256(json.dumps([identity, texts.tolist(), 128, "mean-v1"]).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{key}.npy"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {value.name for value in session.get_inputs()}

    def encode(batch):
        tokens = tokenizer.encode_batch(list(batch))
        mask = np.asarray([x.attention_mask for x in tokens], dtype=np.int64)
        values = {
            "input_ids": np.asarray([x.ids for x in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([x.type_ids for x in tokens], dtype=np.int64),
        }
        hidden = session.run(None, {name: values[name] for name in inputs})[0]
        if hidden.ndim != 3:
            raise ValueError("Expected token-level encoder output")
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    if path.exists():
        vectors = np.load(path, allow_pickle=False)
    else:
        vectors = np.concatenate([encode(texts[i:i + 8]) for i in range(0, len(texts), 8)])
        np.save(path, vectors, allow_pickle=False)
    encode(texts[:1])
    times = []
    for text in texts[:20]:
        now = time.perf_counter()
        encode([text])
        times.append((time.perf_counter() - now) * 1000)
    return vectors, {**identity, "onnx_bytes": model.stat().st_size, "median_warm_encode_ms": float(np.median(times))}


def evaluate(gold, predicted):
    result = metrics(gold, predicted)
    result["prediction_counts"] = {label: int(sum(predicted == label)) for label in LABELS}
    result["against_false_positives"] = int(sum((predicted == "AGAINST") & (gold != "AGAINST")))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--grading-model", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".encoder-cache"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read(args.data)
    texts = np.array([r["Translated_Tweet"] for r in rows])
    group = np.array([normalize(r["Source_Tweet"]) for r in rows])
    gold = np.array([r["Stance"] for r in rows])
    language = np.array([r["Language"] for r in rows])
    if len({r["ID"] for r in rows}) != len(rows) or any(not normalize(t) for t in texts):
        raise ValueError("Expected unique source IDs and complete translations")
    strata = np.array([f"{l}:{s}" for l, s in zip(language, gold, strict=True)])
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(texts, strata, group))
    for train, test in folds:
        if {normalize(t) for t in texts[train]} & {normalize(t) for t in texts[test]}:
            raise ValueError("Cross-validation translated text overlap")
    split = [[rows[i]["ID"] for i in test] for _, test in folds]
    def by_language(pred):
        return {l: evaluate(gold[language == l], pred[language == l]) for l in sorted(set(language))}
    result = {
        "label_order": LABELS, "seed": 42,
        "data_sha256": fingerprint(args.data),
        "fold_manifest_sha256": hashlib.sha256(json.dumps(split).encode()).hexdigest(),
        "grading_model_sha256": fingerprint(args.grading_model / "model.onnx"),
        "results": {},
    }
    predictions = grading_predict(
        [{"Id": row["ID"], "text": row["Translated_Tweet"]} for row in rows], args.grading_model, LABELS,
    )
    result["results"]["grading_model_in_sample"] = by_language(np.array([p for _, p in predictions]))
    if args.encoder:
        x, result["encoder"] = embed(texts, args.encoder, args.cache)
        for strategy, weight in [("standard", None), ("class_weighted", "balanced")]:
            pred = np.empty_like(gold)
            for train, test in folds:
                head = LogisticRegression(class_weight=weight, max_iter=1000, random_state=42)
                head.fit(x[train], gold[train])
                pred[test] = head.predict(x[test])
            result["results"][strategy] = by_language(pred)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
