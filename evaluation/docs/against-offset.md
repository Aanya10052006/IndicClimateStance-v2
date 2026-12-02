# Experimental Against logit offset

Latest main at the start was the PR #6 merge, 73a9684. No serving changes.
The supplied labels offered no verified independent Hindi/Bengali set, so
this reuses the 314 translated training rows and SHA-verified PR #2 folds.
The outer rows are held out from offset selection, but seen by the checkpoint.

From evaluation/, with NumPy, scikit-learn and Node installed, run:
```sh
python against_offset.py --data /private/leakage_controlled_train.csv \
  --model /private/grading-model --assets /private/browser-onnx \
  --reference /path/to/pr2/evaluation/docs/encoder-benchmark.json \
  --diagnostics /path/to/pr2/evaluation/docs/diagnostics.json \
  --private-out /private/new-logits.json --report docs/against-offset-results.json
```

The full-precision artifact hashes and label order were verified. Automatic
review blocked its fresh inference due to unexpected Microsoft telemetry.
The completed run used the pinned deployment INT8 WASM assets in Node, on
CPU, with variable-length 128-token inputs and no frontend rules. The
reference and diagnostic JSON files are in the onnx-matched-evaluation branch.

Fixed grid: 0, 0.25, 0.5, 1, 1.5, 2. Development selection required at least
three Against source groups per language, at least one added detection per
language, at most one added false Against per language, and no macro F1 drop
over 0.03 per language. Maximize the smaller recall gain and break ties in
favor of the smaller offset. All three folds chose zero. Bengali already
recovered 5/5 in-sample, making a two-language gain impossible on these data.

Hindi macro F1 stayed 0.8508, with Against precision 1.0, recall 0.4, 2/5
true positives and zero false positives from either other class. Bengali
macro F1, precision and recall stayed 1.0, with 5/5 and zero false positives.
JSON includes each fold's confusion matrices and class margin quantiles.
Two of the three missed Hindi Against rows are within two logit points,
but the user's separate diagnostic was 5.027 points behind FAVOR. Its raw
logits, in canonical order, were approximately -1.360, 3.667, -2.299.
It remained FAVOR at both the locked zero and the grid maximum. The prior
diagnostics stayed at 2/8. Diagnostics were scored after locking the folds.
Recommend zero. These data do not support a deployment change.
