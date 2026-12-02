"""Score the locked grading artifact and MiniLM heads on frozen review rows."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from annotation_handoff import INTAKE, REVIEW, ROOT, TARGET, read
from benchmark_cpu import LABELS, read as read_data
from benchmark_encoder import embed, evaluate, fingerprint
from predict_csv import predict


def comparison(gold, original, candidate):
    def recall(pred):
        against = gold == "AGAINST"
        return float(np.mean(pred[against] == "AGAINST")) if against.any() else None

    baseline, proposed = recall(original), recall(candidate)
    return (
        f1_score(gold, candidate, labels=LABELS, average="macro", zero_division=0)
        - f1_score(gold, original, labels=LABELS, average="macro", zero_division=0),
        proposed - baseline if baseline is not None else None,
    )


def intervals(gold, original, candidate, groups):
    rng = np.random.default_rng(42)
    members = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
    if len(members) < 2:
        return {"macro_f1_delta": None, "against_recall_delta": None}
    scores, recalls = [], []
    for _ in range(300):
        chosen = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        f1, recall = comparison(gold[chosen], original[chosen], candidate[chosen])
        scores.append(f1)
        if recall is not None:
            recalls.append(recall)
    return {
        "macro_f1_delta": np.quantile(scores, [.025, .975]).tolist(),
        "against_recall_delta": np.quantile(recalls, [.025, .975]).tolist() if recalls else None,
        "replicates_with_against": len(recalls),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen_dir", type=Path)
    for name in ("training", "grading-model", "encoder", "cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    frozen = args.frozen_dir / "frozen.csv"
    manifest = json.loads((args.frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    pins = json.loads((ROOT / "docs/encoder-benchmark.json").read_text(encoding="utf-8"))
    grading_hashes = {
        "model.onnx": pins["grading_model_sha256"],
        "tokenizer.json": "bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088",
        "config.json": "9a6a15e9627bc2b7b972598b26ee6a08f722e27d001e839207a6131789f39442",
    }
    expected = [
        (frozen, manifest["frozen_sha256"]),
        (args.frozen_dir / "splits.csv", manifest["split_sha256"]),
        (args.training, manifest["training_sha256"]),
        (args.training, pins["data_sha256"]),
        (args.encoder / "model.onnx", pins["encoder"]["onnx_sha256"]),
        (args.encoder / "tokenizer.json", pins["encoder"]["tokenizer_sha256"]),
        *((args.grading_model / name, digest) for name, digest in grading_hashes.items()),
    ]
    for path, digest in expected:
        if fingerprint(path) != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
    rows = list(read(frozen, INTAKE + REVIEW[1:] + ["label"]).values())
    if not rows:
        p.error("No resolved independent rows. Finish blind reviews and adjudication first.")
    gold = np.asarray([r["label"] for r in rows])
    langs = np.asarray([r["language"] for r in rows])
    groups = np.asarray([r["source_group"] for r in rows])
    training = read_data(args.training)
    train_x, _ = embed(np.array([r["Translated_Tweet"] for r in training]), args.encoder, args.cache)
    test_x, _ = embed(np.array([r["text"] for r in rows]), args.encoder, args.cache)
    train_y = [r["Stance"] for r in training]
    original = np.array([stance for _, stance in predict(
        [{"Id": r["id"], "text": r["text"]} for r in rows], args.grading_model, LABELS,
    )])
    report = {"frozen_sha256": manifest["frozen_sha256"], "split_sha256": manifest["split_sha256"],
              "label_order": LABELS, "pilot": manifest["pilot"], "results": {}}
    for key, weight in (("standard", None), ("weighted", "balanced")):
        head = LogisticRegression(max_iter=1000, class_weight=weight, random_state=42)
        candidate = head.fit(train_x, train_y).predict(test_x)
        result = {}
        for lang in ("Hindi", "Bengali"):
            mask = langs == lang
            if not mask.any():
                result[lang] = {"support_sufficient": False, "passes": False}
                continue
            actual, base, proposal = gold[mask], original[mask], candidate[mask]
            stats = evaluate(actual, proposal)
            against = stats["report"]["AGAINST"]
            f1, recall = comparison(actual, base, proposal)
            enough = all(sum(actual == label) >= TARGET for label in LABELS)
            result[lang] = {
                "grading": evaluate(actual, base), "candidate": stats,
                "against_true_positives": stats["confusion_matrix"][0][0],
                "against_false_positives_by_gold": {
                    "FAVOR": stats["confusion_matrix"][1][0], "NONE": stats["confusion_matrix"][2][0],
                },
                "source_groups": len(set(groups[mask])), "support_sufficient": enough,
                "macro_f1_delta": f1, "against_recall_delta": recall,
                "paired_group_bootstrap_95": intervals(actual, base, proposal, groups[mask]),
                "passes": enough and recall is not None and recall >= .10 - 1e-12
                and against["precision"] >= .70 and f1 >= -.03 - 1e-12,
            }
        report["results"][key] = {"per_language": result, "meets_numeric_criteria": all(r["passes"] for r in result.values())}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
