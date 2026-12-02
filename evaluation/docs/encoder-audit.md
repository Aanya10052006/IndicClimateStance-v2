# Matched CPU model comparison

The comparison reuses the three source-group folds from PR #1 and the same 314 labeled translated rows. The full reports in `encoder-benchmark.json` give per-class support, precision, recall and F1, prediction counts, and confusion matrices in AGAINST, FAVOR, NONE order. The data SHA and fold-manifest SHA pin the evaluation. The existing DistilBERT checkpoint was trained on these translations. Its in-sample results are a matched-row diagnostic and cannot be ranked against out-of-fold candidates as if both were held out.

| Model | Hindi macro F1 | Hindi Against true / false positives | Bengali macro F1 | Bengali Against true / false positives |
| --- | ---: | ---: | ---: | ---: |
| DistilBERT original ONNX, in-sample | 0.851 | 2 / 0 | 1.000 | 5 / 0 |
| Unbalanced char TF-IDF, out-of-fold | 0.437 | 0 / 0 | 0.427 | 0 / 0 |
| Frozen MiniLM, standard head, out-of-fold | 0.569 | 0 / 0 | 0.500 | 0 / 0 |
| Frozen MiniLM, class-weighted head, out-of-fold | 0.614 | 1 / 7 | 0.488 | 0 / 6 |

Against support is five per language. The weighted MiniLM head changed five Hindi Favor and two Hindi None rows to Against. It also changed two Bengali Favor and four Bengali None rows to Against. Promotion requires credible Against gains in both languages alongside preserved macro F1 and manageable false positives on independent data. No available candidate meets that bar. The published model card tags Hindi but does not explicitly tag Bengali, so Bengali support is evaluated empirically here.

The frozen encoder is the Apache-2.0 multilingual MiniLM ONNX model at revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, using `onnx/model_quint8_avx2.onnx` and `tokenizer.json`. Its ONNX weights are about 113 MiB. The run used two ONNX CPU threads and a roughly 11 ms warm median encoder time per statement on this workspace. The local embedding cache keys by model and tokenizer hashes, revision, input fingerprint, pooling, and token limit. The classifier is fitted on each fold's training set. No weights were uploaded or promoted.

A brief public-data search found the task's English-source recommendations and a separate system using translated and synthetic data. Neither provided a verified independent natural Hindi/Bengali sample with matching labels and known reuse conditions for this experiment. No external labeled rows were added. The grading checkpoint's framework weights were unavailable, and no transformer fine-tuning was run.

## Runtime and deployment

On all 314 matched translations, original CPU ONNX and INT8 browser-path WASM returned identical labels. This test used the same JavaScript/WASM inference module in Node, without the DOM and without explicit-statement overrides. No INT8 winning score was within five percentage points of the runner-up on these rows. Both models also agreed on all eight prior hand-written diagnostics, including six incorrect outputs. The rules in the current frontend are a separate path and show no percentage when used.

The local deployment build downloaded and checksum-verified all 18 assets from the current `MODEL_ASSET_BASE_URL`. The production Git revision remains `5219b5e47457392b9e0ba9c8e6ac51fd87013ed0`. No production deployment or rollback was triggered. If a future switch needs to be reverted, redeploy that verified revision with its existing asset URL and manifest.
