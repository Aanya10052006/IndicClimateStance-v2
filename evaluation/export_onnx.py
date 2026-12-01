"""Export a freshly trained checkpoint for the inference app."""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("model"))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint, local_files_only=True).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = tokenizer("Climate change", return_tensors="pt", padding="max_length", max_length=128)
    torch.onnx.export(
        model, (inputs["input_ids"], inputs["attention_mask"]), args.out / "model.onnx",
        input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17,
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                      "attention_mask": {0: "batch", 1: "tokens"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    tokenizer.save_pretrained(args.out)
    model.config.save_pretrained(args.out)


if __name__ == "__main__":
    main()
