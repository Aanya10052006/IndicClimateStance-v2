# CPU DistilBERT retraining experiment

The experiment uses the same 314 translated comments and three source-group
folds as the frozen MiniLM comparison. It checks the input and fold hashes
against that report. Translations of the same normalized English source stay
together, and normalized translated text cannot overlap across the fold boundary.

Both approaches start from the multilingual DistilBERT masked-language model
revision `45c032ab32cc946ad88a166f7cb282f58c753c2e`, available at
[Hugging Face](https://huggingface.co/distilbert/distilbert-base-multilingual-cased/tree/45c032ab32cc946ad88a166f7cb282f58c753c2e).
Download `config.json`, `tokenizer.json`, and `model.safetensors` from that
revision into one local directory. The experiment uses neither the production
classifier nor new task data.

Use Python 3.12 with the CPU build of PyTorch. From `evaluation/`, run:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.25.0 scikit-learn==1.8.0
python benchmark_distilbert.py --base /path/to/base --data /path/to/leakage_controlled_train.csv --reference /path/to/encoder-benchmark.json --mode frozen --threads 2 --out docs/distilbert-frozen.json
python benchmark_distilbert.py --base /path/to/base --data /path/to/leakage_controlled_train.csv --reference /path/to/encoder-benchmark.json --mode full --out docs/distilbert-full.json
```

Use the published [encoder comparison report](https://github.com/Aanya10052006/IndicClimateStance-v2/blob/7e54dad558a716614473b87f7d81930e6b61e0c7/evaluation/docs/encoder-benchmark.json)
for `--reference`. The frozen experiment caches first-token representations
in memory and trains a new linear head per fold. The full experiment trains
the encoder and a fresh DistilBERT classification head. Both compare ordinary
cross-entropy with the repository's square-root inverse-frequency weights
computed inside each training fold. Each run uses three fixed epochs and a
fixed seed. Outer fold results are scored once, with no checkpoint selection
or release gate applied to these rows. The production gate still applies to
future release candidates evaluated on their own development set.

This test uses held-out translated comments, with only five Against examples
per language. It does not establish performance on independent natural comments.
The existing production model trained on these translations. Its results on
these rows are in-sample and do not serve as a held-out baseline.

## Frozen encoder results

| Head loss | Hindi macro F1 | Hindi Against | Bengali macro F1 | Bengali Against |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.343 | 0/5 | 0.385 | 0/5 |
| Weighted | 0.375 | 0/5 | 0.395 | 0/5 |

Neither head predicted Against. See the JSON report for class-level results
and confusion matrices.

## Full fine-tuning results

| Loss | Hindi macro F1 | Hindi Against TP / Favor FP / None FP | Bengali macro F1 | Bengali Against TP / Favor FP / None FP |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.468 | 0/5 / 0 / 0 | 0.459 | 0/5 / 0 / 0 |
| Weighted | 0.427 | 0/5 / 0 / 0 | 0.439 | 0/5 / 0 / 0 |

The full JSON report includes per-fold and pooled confusion matrices and per-class metrics.

## Balanced sampler

Run the full fine-tuning command above with
`--strategies sampler --out docs/distilbert-sampler.json`.
The sampler gives every row an inverse training-fold class frequency, draws
one training-fold's worth of examples with replacement per epoch, and uses
ordinary cross-entropy. All other settings match the full fine-tuning runs.

| Language | Macro F1 | Against caught | Against precision | False Against from Favor / None |
| --- | ---: | ---: | ---: | ---: |
| Hindi | 0.416 | 0/5 | 0.000 | 1 / 0 |
| Bengali | 0.448 | 0/5 | 0.000 | 1 / 0 |

## Claim and comment input

Append `--with-claim` to the frozen command and use
`--out docs/distilbert-claim-frozen.json`. Append
`--with-claim --strategies standard --out docs/distilbert-claim-full.json`
to the full command, replacing its original output path.
The second sequence is the fixed Hindi or Bengali translation of the target
claim. The 128-token budget truncates the comment first. The same learned
stance labels, base checkpoint, seed, and source-group folds apply. This
experiment uses supervised stance classification with no NLI label mapping.

| Mode and loss | Language | Macro F1, comment → paired | Against caught, comment → paired | Paired false Against from Favor / None |
| --- | --- | ---: | ---: | ---: |
| frozen standard | Hindi | 0.343 → 0.323 | 0/5 → 0/5 | 0 / 0 |
| frozen standard | Bengali | 0.385 → 0.365 | 0/5 → 0/5 | 0 / 0 |
| frozen weighted | Hindi | 0.375 → 0.387 | 0/5 → 0/5 | 0 / 0 |
| frozen weighted | Bengali | 0.395 → 0.396 | 0/5 → 0/5 | 0 / 0 |
| full standard | Hindi | 0.468 → 0.360 | 0/5 → 0/5 | 0 / 0 |
| full standard | Bengali | 0.459 → 0.397 | 0/5 → 0/5 | 0 / 0 |
