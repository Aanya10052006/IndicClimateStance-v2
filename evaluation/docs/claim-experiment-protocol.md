# Claim-conditioned experiment protocol

This protocol was recorded before running the candidates. Reuse the PR #2 three grouped folds and its 314 translated rows. Preserve the original English SemEval split. The eight prior examples are diagnostics only. The English adjudicated comments and official grading file are excluded from fitting and selection.

Run two fixed comparisons. First, use the comment as the premise and the matching claim as the hypothesis. Map contradiction to AGAINST, entailment to FAVOR, and neutral to NONE. Apply no score calibration. Second, compare the standard MiniLM logistic head with the same head plus all recorded synthetic training examples. Make no post-result changes to the modeling settings.

A replacement requires an independent evaluation on natural, adjudicated Hindi and Bengali comments with at least 30 examples per class per language, grouped by related source. Against recall must improve by at least 10 percentage points in each language, with Against precision at least 0.70, and overall macro F1 may fall by at most 0.03 per language. At 30 cases, 10 points represents three decisions, so also inspect uncertainty and examples of false alarms. Five Against rows are exploratory only. Never use the professor's file for selection.

## CPU results

The 157-row folds per language match PR #2 by data and fold-manifest SHA. The standard MiniLM control reproduced the committed reports exactly. Added independently labeled natural source groups: **0**. Reviewed the task-related public FIRE repository and the MIT Indic climate model card. The former describes English training and a Hindi/Bengali evaluation task. The latter describes translated and partly synthetic data and handwritten test comments. Neither verified the provenance and reuse terms for independent natural labels suitable for this run. No external stance text or grading data was used.

| Candidate | Hindi macro F1 | Hindi Against TP / Favor FP / None FP | Bengali macro F1 | Bengali Against TP / Favor FP / None FP |
| --- | ---: | --- | ---: | --- |
| MiniLM standard | 0.569 | 0 / 0 / 0 | 0.500 | 0 / 0 / 0 |
| MiniLM weighted (PR #2) | 0.614 | 1 / 5 / 2 | 0.488 | 0 / 2 / 4 |
| MiniLM standard + 48 synthetic rows | 0.564 | 0 / 0 / 0 | 0.486 | 0 / 0 / 0 |
| Fixed claim NLI | 0.212 | 0 / 1 / 0 | 0.191 | 1 / 48 / 25 |

Against support is five per language. The synthetic set has eight examples per label per language, generated for training only, and was screened for exact normalized matches against translated inputs, originals and prior diagnostics. The original DistilBERT scores on these translations remain **in-sample**, as documented in PR #2. No production choice was made using that comparison.

The pinned MIT NLI export is about 428 MB, with a warm median of 8.7 ms for single-example CPU inference including tokenization on this workspace. It uses the comment as premise. The Hindi and Bengali hypotheses both express that climate change truly is a cause for concern. Hindi is covered by XNLI training. Bengali is an exploratory transfer language and was not validated by XNLI. The graph's logits are mapped from the export config, and inference uses a 192-token limit preserving the hypothesis. No margin or calibration was fitted.

On the separately authored probes, the NLI path handled Hindi quotation, policy criticism and rebuttal as expected. It marked all three corresponding Bengali probes Against, including a quoted denial and a rebuttal that actually supports the claim. Entailment and contradiction about the literal premise are imperfect proxies for the author's stance. The Bengali NLI failure and lower macro F1 rule out promotion. The full class metrics and matrices are in `claim-results.json`. The production browser and batch artifact remain unchanged. PR #2 verified the two 1,000-row CPU runs and deployment build, which were not repeated for unchanged artifacts.
