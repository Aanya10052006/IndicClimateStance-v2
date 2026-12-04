"""Exploratory CPU logit-offset audit. No production inference changes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import unicodedata
import subprocess

LABELS = ("AGAINST", "FAVOR", "NONE")
LANGUAGES = ("Hindi", "Bengali")
GRID = (0., .25, .5, 1., 1.5, 2.)
HASHES = {
    "model.onnx": "d5e7db45ef0d3dccfed9838f691a13efbd899f954e5bc69d1e9f3164f96aa7fd",
    "tokenizer.json": "bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088",
    "config.json": "9a6a15e9627bc2b7b972598b26ee6a08f722e27d001e839207a6131789f39442",
}
SCREENSHOT = "मुझे नहीं लगता कि जलवायु परिवर्तन कोई गंभीर चिंता का विषय है।"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def inference(root, assets):
    for name, expected in HASHES.items():
        if digest(root / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if tuple(config["id2label"][str(i)] for i in range(3)) != LABELS:
        raise ValueError("Unexpected label mapping")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "deployment/assets.json").read_text())
    for name, expected in manifest.items():
        if digest(assets / name) != expected:
            raise ValueError(f"Browser asset checksum mismatch: {name}")

    def infer(texts):
        reply = subprocess.run(
            ["node", str(Path(__file__).with_name("against_offset_logits.mjs")), str(assets.resolve())],
            input=json.dumps([t.strip() for t in texts]), text=True, capture_output=True, check=True,
        )
        logits = np.array(json.loads(reply.stdout))
        if logits.shape != (len(texts), 3) or not np.isfinite(logits).all():
            raise ValueError("Invalid logits")
        return logits
    return infer


def predict(logits, offset):
    return (logits + np.array([offset, 0., 0.])).argmax(axis=1)


def metrics(gold, predicted):
    matrix = confusion_matrix(gold, predicted, labels=[0, 1, 2])
    tp, favour_fp, none_fp = map(int, matrix[:, 0])
    support = int(matrix[0].sum())
    fp = favour_fp + none_fp
    return {
        "macro_f1": float(f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "against_precision": tp / (tp + fp) if tp + fp else 0.,
        "against_recall": tp / support if support else None,
        "against_tp": tp, "against_support": support,
        "against_fp_favor": favour_fp, "against_fp_none": none_fp,
        "confusion_actual_by_predicted": matrix.tolist(),
    }


def select(gold, langs, logits, groups):
    # Small fixed grid and minimum development support. Require improvement in both
    # languages, at most one added false alarm each, and <= .03 macro F1 loss.
    if any(len(set(groups[(langs == language) & (gold == 0)])) < 3 for language in LANGUAGES):
        return 0., "insufficient development Against groups"
    masks = [langs == language for language in LANGUAGES]
    baseline = [metrics(gold[m], predict(logits[m], 0.)) for m in masks]
    choices = []
    for offset in GRID[1:]:
        candidate = [metrics(gold[m], predict(logits[m], offset)) for m in masks]
        if all(c["against_tp"] > b["against_tp"]
               and c["against_fp_favor"] + c["against_fp_none"] <= b["against_fp_favor"] + b["against_fp_none"] + 1
               and c["macro_f1"] >= b["macro_f1"] - .03
               for b, c in zip(baseline, candidate, strict=True)):
            choices.append((min(c["against_recall"] - b["against_recall"]
                                for b, c in zip(baseline, candidate, strict=True)), -offset))
    return (-max(choices)[1], "passes development limits") if choices else (0., "no grid value meets limits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "assets", "reference", "diagnostics", "private-out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if digest(args.data) != reference["data_sha256"]:
        raise ValueError("Training data differs from the existing benchmark")
    with args.data.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    gold = np.array([LABELS.index(r["Stance"]) for r in rows])
    langs = np.array([r["Language"] for r in rows])
    groups = np.array([normalize(r["Source_Tweet"]) for r in rows])
    texts = [r["Translated_Tweet"] for r in rows]
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(
        texts, [f"{l}:{LABELS[y]}" for l, y in zip(langs, gold, strict=True)], groups))
    manifest = [[rows[i]["ID"] for i in test] for _, test in folds]
    fold_hash = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    if fold_hash != reference["fold_manifest_sha256"]:
        raise ValueError("Source-group fold mismatch")
    infer = inference(args.model, args.assets)
    logits = infer(texts)
    baseline, adjusted = predict(logits, 0.), np.empty_like(gold)
    results = {"runtime": "INT8 ONNX Runtime Web WASM in Node (CPU)", "label_order": LABELS, "grid": GRID, "fold_sha256": fold_hash, "folds": []}
    for dev, test in folds:
        if set(groups[dev]) & set(groups[test]) or (
            {normalize(texts[i]) for i in dev} & {normalize(texts[i]) for i in test}
        ):
            raise ValueError("Fold overlap")
        offset, reason = select(gold[dev], langs[dev], logits[dev], groups[dev])
        adjusted[test] = predict(logits[test], offset)
        results["folds"].append({
            "offset": offset, "reason": reason, "languages": {
                l: {"before": metrics(gold[ix], baseline[ix]), "after": metrics(gold[ix], adjusted[ix])}
                for l in LANGUAGES if (ix := test[langs[test] == l]).size
            }})
    gaps = np.max(logits[:, 1:], axis=1) - logits[:, 0]
    results["languages"] = {}
    for l in LANGUAGES:
        mask = langs == l
        results["languages"][l] = {
            "before": metrics(gold[mask], baseline[mask]), "after": metrics(gold[mask], adjusted[mask]),
            "against_margin": {
                label: np.round(np.quantile(gaps[mask & (gold == i)], [0, .25, .5, .75, 1]), 4).tolist()
                for i, label in enumerate(LABELS)
            },
        }
    diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    diagnostics.append(["Hindi", "AGAINST", SCREENSHOT])
    probe_logits = infer([text for _, _, text in diagnostics])
    unique_offsets = sorted({0., *(f["offset"] for f in results["folds"])})
    results["diagnostics"] = {
        "screenshot_logits": probe_logits[-1].tolist(),
        "screenshot_against_gap": float(np.max(probe_logits[-1, 1:]) - probe_logits[-1, 0]),
        "screenshot_label_at_grid_max": LABELS[predict(probe_logits[-1:], max(GRID))[0]],
        "locked": {
            str(offset): {
                "screenshot_prediction": LABELS[predict(probe_logits[-1:], offset)[0]],
                "prior_correct": sum(LABELS[p] == gold for p, (_, gold, _) in
                                     zip(predict(probe_logits[:-1], offset), diagnostics[:-1], strict=True)),
            } for offset in unique_offsets
        },
    }
    with args.private_out.open("x", encoding="utf-8") as file:
        json.dump({"rows": [{"id": row["ID"], "logits": logit.tolist()}
                            for row, logit in zip(rows, logits, strict=True)],
                   "diagnostic_logits": probe_logits.tolist()}, file)
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
