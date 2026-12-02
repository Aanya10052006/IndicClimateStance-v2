# Independent Hindi and Bengali evaluation

This workflow depends on draft PR #3. The Vercel frontend, the original grading ONNX, the deployed INT8 model, and the grading CSV runner are unchanged.

## What to collect

Collect naturally written Hindi and Bengali climate comments outside the professor and organizer test sets. Start with sources whose terms permit the intended private research reuse, or request permission and keep its record. Exclude handles and other identifying fields from the text and reviewer sheets. Record source location, collection date, source group, and reuse evidence in the private intake. Prefer multiple discussions per language, distinct denials, clear support, and hard neutral examples such as attributed denial and policy-only criticism. Use one source group for related threads, translations, duplicates, and paraphrases even across languages. The exact-text audit cannot discover all related meanings, so do that grouping manually before freezing.

No eligible rows were located. The project CSVs contain English sources, their translations, or previously studied English comments. The [AISoMe task page](https://aisome2026.my.canva.site/dataset--evaluation) lists its Hindi/Bengali comments as evaluation and its public suggested training sets as English. A [task participant repository](https://github.com/WordsonRobert/climate-stance-fire2026) describes English training. A [separate model card](https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic) describes translated and synthetic training and hand-written evaluations. These did not establish eligible independent natural labels with clear reuse terms. Do not open or use the professor file for this process.

## Blind review and freeze

Copy the [blank templates](annotation-templates/) to a private folder outside this repository. First fill `intake.csv` and `splits.csv`. Assign each source group once to development or evaluation. If new training data are collected later, keep them in development and do not use evaluation text or labels for fitting or selection. Keep the established SemEval 316/79 split intact.

Run these from `evaluation/` with Python 3.12, using the private path in place of `/private/stance`. The private audit data directory must contain the supplied original `leakage_controlled_train.csv`, `train.csv`, `validation_source.csv`, `english_final_adjudicated.csv`, and `hindi_translated.csv`. Existing English comments are excluded because they were previously used in exploratory calibration.

```sh
python -m pip install -r requirements.txt -r requirements-benchmark.txt
python annotation_handoff.py review-sheets /private/stance/intake.csv --out /private/stance/sheets
```

Give each reviewer only their own generated CSV and the [annotation guide](annotation-guide.md). Both sheets contain only ID, language, text and a blank label, with no model output or other reviewer labels. Conserve the text and ID fields exactly. The adjudicator alone collects the two sheets, records disputed decisions and reasons in `decisions.csv`, and runs:

```sh
python annotation_handoff.py freeze /private/stance/intake.csv \
  --reviewer-1 /private/stance/sheets/reviewer_1.csv \
  --reviewer-2 /private/stance/sheets/reviewer_2.csv \
  --decisions /private/stance/decisions.csv \
  --splits /private/stance/splits.csv \
  --training /private/stance/data/leakage_controlled_train.csv \
  --out /private/stance/freeze-v1
```

The existing validator resolves review agreements and requires a rationale for adjudication. Both decisions remain in private output. Unresolved rows remain in `unresolved.csv` and never enter `frozen.csv`. An unresolved item is counted under a tentative label only when reviewers supplied exactly one distinct canonical label between them. All other unresolved items are UNASSIGNED and count once. `manifest.json` records final counts by language and label, remaining to target, source-group counts, and hashes for the split and frozen rows. Below 30 resolved rows in any cell is a pilot. Preserve each freeze directory as a version, with access limited to the evaluation custodian.

## Resume scoring

After adjudication, use the original grading export and pinned MiniLM files from the README. The scorer verifies all asset, training, split and frozen-set hashes. It fits only the two fixed logistic heads on the existing 314 translations. The development split is reserved for future experiments and is unused here.

```sh
python score_independent.py /private/stance/freeze-v1 \
  --training /private/stance/data/leakage_controlled_train.csv \
  --grading-model /private/stance/model --encoder /private/stance/minilm \
  --cache /private/stance/cache --out /private/stance/comparison.json
```

The report scores all three models on identical frozen rows, adds paired source-group bootstrap intervals, and checks the pre-recorded 10-point Against recall gain, 0.70 Against precision, and maximum 0.03 macro F1 drop in each language. Treat these intervals as exploratory when groups are scarce. Class-balanced evaluation precision and macro F1 may differ from what users see under the natural label mix. A threshold pass warrants review, not automatic deployment. Keep any candidate separate until the team approves.

Run `python -m unittest test_annotation_handoff` to reproduce the synthetic workflow test. It exercises blind sheets, exact valid reviewer agreement, adjudicated dispute, unresolved rows, split conflicts and matching normalized text across splits. Synthetic fixtures are not adjudicated data and are never scored as evidence.
