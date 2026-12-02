# Private climate stance annotation

Label the author’s stance toward the claim that climate change is a real concern.

| Label | Rule |
| --- | --- |
| FAVOR | The author endorses the claim, for example by calling climate change a serious risk. |
| AGAINST | The author rejects the claim, for example by saying climate risks are exaggerated or harmless. |
| NONE | The author reports or quotes a claim without endorsing it, discusses the topic without a clear stance, or criticizes a policy without rejecting the claim. |

Negation depends on what is negated. “I disagree that the danger is exaggerated” supports concern. “This tax is a mistake” gives no stance by itself. A quotation followed by the author's endorsement or rebuttal should follow that response. Use UNRESOLVED during review when sarcasm, mixed positions, or unclear attribution prevents a reliable decision. A final label requires two independent reviewers or adjudication. Preserve both initial labels and the adjudicator’s rationale.

Use two private UTF-8 CSVs. The intake header is `id,source_group,language,text,provenance,reuse_terms`. Language must be Hindi or Bengali. Assign the same source group to duplicates, translations, paraphrases and related examples. Record the actual source and permission terms. The review header is `id,reviewer_1,reviewer_2,adjudicated,rationale`. Keep each reviewer's initial labels private until both have responded. Use blank for unfinished reviews. With disagreement, an explicit label and rationale are required to resolve the item.

Run `python validate_annotations.py intake.csv reviews.csv` to see completion, disagreement and unresolved counts. Add `--resolved-out /private/path/resolved.csv` only when ready to write resolved examples. Keep both inputs and the output outside Git. Freeze the natural-text evaluation split before modeling. Examples produced by this project for diagnostics or augmentation are excluded from natural-text evaluation.
