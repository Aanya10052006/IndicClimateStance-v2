# Model and evaluation audit

The production Vercel frontend uses the browser INT8 DistilBERT artifacts pinned by `deployment/assets.json`. Vercel builds from `deployment/` using the configured `MODEL_ASSET_BASE_URL`. The frontend's exact-statement rules are a separate path and display “Explicit statement rule.” The CPU grading runner does not apply those rules. This branch changes neither runtime.

The batch runner uses the original Kaggle Experiment 5 export. Expected SHA-256 values:

| File | SHA-256 |
| --- | --- |
| model.onnx | d5e7db45ef0d3dccfed9838f691a13efbd899f954e5bc69d1e9f3164f96aa7fd |
| tokenizer.json | bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088 |
| config.json | 9a6a15e9627bc2b7b972598b26ee6a08f722e27d001e839207a6131789f39442 |

Both paths map logits to AGAINST, FAVOR, NONE in that order and limit inputs to 128 tokens. The CPU batch runner pads to 128 and uses the tokenizer's attention mask. Browser inference uses variable-length inputs and preserves the final special token on truncation. On the eight hand-written inputs in `diagnostics.json`, the original ONNX and browser WASM INT8 paths agreed on all eight and predicted FAVOR for each. Both matched two gold labels. The browser rule layer separately handled four of the six model errors. This is a small diagnostic, with no basis for asserting general parity or estimating real-world accuracy.

## Data and experiment

- The supplied SemEval climate partition has 395 English rows, split into 316 training and 79 validation sources. The standalone SemEval test file is Atheism-only.
- The leakage-controlled translated set has 157 rows per language, with 5 AGAINST, 85 FAVOR, and 67 NONE each. Hindi ID 947 has a matching English source and label outside validation, but the translation cell is empty. It was excluded.
- The uploaded Hindi and Bengali source-only files are not translated validation data. No independent Hindi/Bengali validation CSV was available locally. The notebook records an earlier 158-row translated validation run.
- The three-fold CPU comparison holds out identical normalized source texts together, stratifies by language and stance, and rejects exact normalized translated-text overlap across folds. Text features are fitted only on training folds. Oversampling repeats AGAINST only in training, up to the FAVOR count. The existing DistilBERT checkpoint was trained on this corpus, so its scores on these folds would not be out-of-fold.
- The two English checks use models fitted on multilingual training rows and their corresponding English originals. SemEval validation is kept separate. The adjudicated comments come from one video and were used in earlier exploratory calibration, so they are not a pristine external test. The official 1,000 rows were unavailable and were not used.

| CPU strategy | Bengali macro F1 | Hindi macro F1 | SemEval English macro F1 | Adjudicated English macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Unbalanced | 0.427 | 0.437 | 0.452 | 0.320 |
| Class-weighted | 0.430 | 0.433 | 0.532 | 0.438 |
| Random oversampling | 0.423 | 0.435 | 0.452 | 0.387 |

All three candidates identified 0 of 5 AGAINST examples in each Indic language. The full per-class results and confusion matrices are in `cpu-benchmark.json`, ordered AGAINST, FAVOR, NONE. The results do not support replacing production. No transformer retraining was performed in this CPU-only workspace.
