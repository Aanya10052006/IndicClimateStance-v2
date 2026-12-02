"""Run fixed NLI and synthetic-training ablations on PR #2 source folds."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from tokenizers import Tokenizer

from benchmark_cpu import normalize, read
from benchmark_encoder import embed, evaluate, fingerprint

CLAIMS = {
    "Hindi": "जलवायु परिवर्तन वास्तव में चिंता का विषय है।",
    "Bengali": "জলবায়ু পরিবর্তন সত্যিই উদ্বেগের বিষয়।",
}
NLI_MAPPING = {"contradiction": "AGAINST", "entailment": "FAVOR", "neutral": "NONE"}
NLI_REVISION = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"


def nli_predict(rows, root):
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    by_id = {int(key): value.lower() for key, value in config["id2label"].items()}
    if by_id.keys() != {0, 1, 2} or set(by_id.values()) != NLI_MAPPING.keys():
        raise ValueError("Unexpected NLI label mapping")
    model = root / "model.onnx"
    tok_file = root / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    tok.enable_truncation(max_length=192, strategy="only_first")
    tok.enable_padding(pad_id=config["pad_token_id"], pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    input_names = {arg.name for arg in session.get_inputs()}

    def predict(batch):
        tokens = tok.encode_batch([(r["Translated_Tweet"], CLAIMS[r["Language"]]) for r in batch])
        features = {
            "input_ids": np.asarray([x.ids for x in tokens], dtype=np.int64),
            "attention_mask": np.asarray([x.attention_mask for x in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([x.type_ids for x in tokens], dtype=np.int64),
        }
        logits = session.run(None, {name: features[name] for name in input_names})[0]
        return [NLI_MAPPING[by_id[int(i)]] for i in logits.argmax(axis=1)]

    result = [value for i in range(0, len(rows), 8) for value in predict(rows[i:i + 8])]
    predict(rows[:1])
    times = []
    for row in rows[:20]:
        now = time.perf_counter()
        predict([row])
        times.append((time.perf_counter() - now) * 1000)
    return np.array(result), {
        "model": "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli", "revision": NLI_REVISION,
        "license": "MIT", "onnx_bytes": model.stat().st_size, "onnx_sha256": fingerprint(model),
        "tokenizer_sha256": fingerprint(tok_file), "config_sha256": fingerprint(root / "config.json"),
        "id2label": by_id, "warm_median_ms": float(np.median(times)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--nli", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    docs = Path(__file__).with_name("docs")
    rows = read(args.data)
    synthetic = read(docs / "synthetic-stance-training.csv")
    previous = json.loads((docs / "encoder-benchmark.json").read_text(encoding="utf-8"))
    normalized = {normalize(r[k]) for r in rows for k in ("Translated_Tweet", "Source_Tweet")}
    diagnostics = json.loads((docs / "diagnostics.json").read_text(encoding="utf-8"))
    normalized.update(normalize(r[2]) for r in diagnostics)
    synthetic_text = [normalize(r["text"]) for r in synthetic]
    if len(set(synthetic_text)) != len(synthetic_text) or normalized.intersection(synthetic_text):
        raise ValueError("Synthetic input duplicates another input or a diagnostic")
    gold = np.array([r["Stance"] for r in rows])
    languages = np.array([r["Language"] for r in rows])
    groups = np.array([normalize(r["Source_Tweet"]) for r in rows])
    strata = [f"{l}:{s}" for l, s in zip(languages, gold, strict=True)]
    texts = np.array([r["Translated_Tweet"] for r in rows])
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(texts, strata, groups))
    manifest = [[rows[i]["ID"] for i in test] for _, test in folds]
    import hashlib
    fold_hash = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    if fold_hash != previous["fold_manifest_sha256"] or fingerprint(args.data) != previous["data_sha256"]:
        raise ValueError("Benchmark rows or folds changed since PR #2")
    def report(pred):
        return {l: evaluate(gold[languages == l], pred[languages == l]) for l in sorted(set(languages))}
    results = {"fold_manifest_sha256": fold_hash, "seed": 42, "results": {}}
    x, results["encoder"] = embed(texts, args.encoder, args.cache)
    augmentation, _ = embed(np.array([r["text"] for r in synthetic]), args.encoder, args.cache)
    extra_y = np.array([r["label"] for r in synthetic])
    for name, augmented in (("minilm_standard", False), ("minilm_synthetic", True)):
        pred = np.empty_like(gold)
        for train, test in folds:
            model = LogisticRegression(max_iter=1000, random_state=42)
            features = np.r_[x[train], augmentation] if augmented else x[train]
            labels = np.r_[gold[train], extra_y] if augmented else gold[train]
            model.fit(features, labels)
            pred[test] = model.predict(x[test])
        results["results"][name] = report(pred)
    if results["results"]["minilm_standard"] != previous["results"]["standard"]:
        raise ValueError("MiniLM baseline failed its reproducibility check")
    if args.nli:
        pred, results["nli"] = nli_predict(rows, args.nli)
        results["results"]["nli_fixed"] = report(pred)
        probes = read(docs / "nli-diagnostics.csv")
        predicted, _ = nli_predict(probes, args.nli)
        results["nli_diagnostics"] = [
            {"id": r["ID"], "expected": r["Stance"], "predicted": value}
            for r, value in zip(probes, predicted, strict=True)
        ]
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
