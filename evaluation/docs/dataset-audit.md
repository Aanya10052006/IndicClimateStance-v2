# Dataset audit for the submission team

Counts below are from the supplied project CSVs. The 1,000-row professor set is a separate final evaluation.

| File or split | Language | Against | Favor | None | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Leakage-controlled training | Hindi | 5 | 85 | 67 | 157 |
| Leakage-controlled training | Bengali | 5 | 85 | 67 | 157 |
| Training total | Hindi and Bengali | 10 | 170 | 134 | 314 |
| Recovered held-out source | English | 3 | 42 | 34 | 79 |
| Adjudicated comments | English | 27 | 37 | 134 | 198 |
| Professor final evaluation | Hindi and Bengali | Unknown | Unknown | Unknown | 1,000 expected |

The three supplied split files above contain 591 records in total. The two copies of the recovered validation CSV are counted once. The notebook reports a 158-row translated validation split, generated from held-out source texts with IndicTrans2. Its translated CSV was unavailable for an independent audit. Do not add translated validation rows to the unique-source count.

The 314 training IDs and the 79 recovered validation IDs have no exact overlap in the supplied files. Exact normalized English source text matches across those two files were also absent in the earlier baseline check. These checks do not measure semantic or near-duplicate leakage.

## Evidence to verify as a team

- SemEval source labels and tweets were used in the project. Record the exact dataset release, download location, filtering, and how the supplied training variant was assembled.
- The validation notebook uses AI4Bharat IndicTrans2 for English-to-Indic translation. The GitHub training-data translation script uses Google Translate via `deep_translator` to translate existing SemEval samples. Confirm that the final training CSV was produced by that script and record any alternate translation passes.
- The adjudicated English CSV has source URLs, three annotator fields, final labels, and review notes. The file layout establishes those fields. Confirm collection method, annotation instructions, who resolved disagreements, and any model involvement with the team before writing about them.
- The model target is the claim that climate change is a real concern. Favor supports the claim, Against opposes it, and None conveys no clear stance toward it. Confirm the exact annotation edge-case rules and the professor's expected output tokens.
- The public-facing experiment metrics currently available for independent comparison were computed on English sets. Hindi and Bengali example predictions are functional smoke tests. Wait for the professor's scores before reporting final Hindi and Bengali evaluation results.
