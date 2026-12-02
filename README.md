# IndicClimateStance-v2

IndicClimateStance-v2 classifies the stance of Hindi and Bengali text toward the claim **“Climate Change is a Real Concern.”** The project includes a browser demo, a CPU-based batch prediction tool, and reproducible experiments on different training strategies.

**Live demo:** [IndicClimateStance-v2 on Vercel](https://indicclimatestance-v2-deployment.vercel.app/)

## What the labels mean

| Label | Meaning |
| --- | --- |
| `FAVOR` | The author supports the claim that climate change is a real concern. |
| `AGAINST` | The author rejects or downplays that claim. |
| `NONE` | The author expresses no clear stance toward the claim. This includes neutral reporting or quoting another person's view without endorsing it. |

## How the project works

| Component | Implementation |
| --- | --- |
| Model | Multilingual DistilBERT fine-tuned for three-class stance classification |
| Browser demo | Quantized INT8 ONNX inference using ONNX Runtime Web on Vercel |
| Batch prediction | Full-precision ONNX inference on CPU with a Python CSV runner |
| Experiment code | Training, evaluation, and reproducibility scripts under `evaluation/` |
| Frontend | Static interface under `deployment/` with text input, example buttons, stance, and model score |

The browser demo identifies explicit statement rules separately when they supply the displayed result. The batch runner uses model inference for every row. The displayed model score is the model’s score for its selected label.

## Dataset and evaluation

The project preserves the original English SemEval climate source split of **316 training and 79 validation rows**. The multilingual benchmark uses **314 translated examples**, with **157 per language**. Each language has 85 `FAVOR`, 67 `NONE`, and 5 `AGAINST` examples.

The retraining experiments use **three source-group folds**. Related translations stay together, and each fold trains a fresh classifier using only its training groups. The professor’s grading file and handwritten diagnostic examples were excluded from training and model selection.

## Experiment results

The following results are from the same held-out translation folds. Macro F1 gives each stance class equal weight.

| DistilBERT experiment | Hindi macro F1 | Bengali macro F1 | Hindi `AGAINST` caught | Bengali `AGAINST` caught |
| --- | ---: | ---: | ---: | ---: |
| Full fine-tuning with standard loss | 0.468 | 0.459 | 0/5 | 0/5 |
| Full fine-tuning with weighted loss | 0.427 | 0.439 | 0/5 | 0/5 |
| Full fine-tuning with balanced sampling | 0.416 | 0.448 | 0/5 | 0/5 |
| Full fine-tuning with claim + comment | 0.360 | 0.397 | 0/5 | 0/5 |

Adding the claim reduced macro F1 in both languages. An additional experiment that boosted the `AGAINST` score selected a zero adjustment in all three development folds. The project retained the audited DistilBERT model for the demo and grading.

- [Training comparisons, commands, and confusion matrices](https://github.com/Aanya10052006/IndicClimateStance-v2/pull/8)
- [AGAINST score adjustment experiment](https://github.com/Aanya10052006/IndicClimateStance-v2/pull/7)

## Run batch prediction locally

Use Python 3.12 and the separately supplied **original full-precision ONNX export**. Extract it so `model.onnx`, `config.json`, and `tokenizer.json` are directly inside `evaluation/model/`.

From the repository root, open PowerShell and run:

```powershell
cd evaluation
py -3.12 -m pip install -r requirements.txt
```

When the evaluator provides the input, run:

```powershell
$GroupId = Read-Host "Exact group ID"
$InputCsv = Read-Host "Full path to input.csv"
py -3.12 .\predict_csv.py --input $InputCsv --group-id $GroupId --model-dir .\model
```

- **Input** is a UTF-8 CSV with exactly `Id,text` and 1,000 data rows.
- **Output** is `output_<group_id>.csv` with exactly `Id,label`.
- The runner preserves ID order and leading zeros and rejects duplicate IDs and malformed rows.
- A synthetic rehearsal verified that the runner processed all 1,000 rows and preserved their IDs. The official grading CSVs are kept private.

## Deployment

The Vercel project builds from `deployment/`. It fetches the versioned browser model assets at build time using `MODEL_ASSET_BASE_URL`. The local grading runner loads its ONNX files separately and runs on CPU.

## Limitations

The current classifier can predict `FAVOR` for clear Hindi and Bengali denials. The retraining benchmark contains only five `AGAINST` examples per language and uses translated text. Its results are useful for comparing experiments on the same data. Performance on independent, naturally written Hindi and Bengali comments remains unverified.

## Team contributions

| Team member | Scope of work | Status and evidence |
| --- | --- | --- |
| **Aanya Srivastava** ([@YOUR_GITHUB_USERNAME](https://github.com/YOUR_GITHUB_USERNAME)) | Led project implementation, including model experiments, the frontend and deployment, and the CPU grading workflow. | Completed. See the repository history and [experiment PR #8](https://github.com/Aanya10052006/IndicClimateStance-v2/pull/8). |
| **Bipasha Basu** ([@TEAMMATE_1_USERNAME](https://github.com/TEAMMATE_1_USERNAME)) | Live demo QA. Test six Hindi and Bengali statements covering all three labels. Record expected and actual labels and identify model responses and frontend rule responses. | Assigned. Add the PR link for `docs/demo-qa.md` after submission. |
| **Aman Chaudhary** ([@TEAMMATE_2_USERNAME](https://github.com/TEAMMATE_2_USERNAME)) | Grading workflow QA. Run the synthetic 1,000-row rehearsal and record the setup, command, runtime, and checks for schema, ID order, and leading zeros. | Assigned. Add the PR link for `docs/grading-rehearsal.md` after submission. |
