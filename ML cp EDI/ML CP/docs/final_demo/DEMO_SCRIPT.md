# Final Project Demonstration Script

Suggested duration: 7–10 minutes. Run from the project root in PowerShell or a terminal.

## 1. Introduce the project (45 seconds)

“This project builds a synthetic-data pipeline for an agentic AI banking-support assistant. It generates fictional customer-support trajectories, validates tool use and policy constraints, scores and deduplicates examples, versions the dataset, and evaluates retrieval baselines on held-out tasks. All banking tools are local mocks.”

## 2. Show the project structure (45 seconds)

Point out:
- `seeds/`: scenario definitions and constraints.
- `src/synthbank/`: generation, mock tools, validation, scoring, deduplication and evaluation.
- `data/expanded/`: offline synthetic, counterfactual and stress datasets.
- `data/evaluation/`: held-out benchmark.
- `reports/`: recorded baseline and ablation results.

## 3. Run offline generation (1 minute)

```bash
python -m src.synthbank.cli generate --seeds seeds/seeds.jsonl --output work/demo_run/generated --variants 12
```

The recorded demonstration run generated 300 examples, accepted 300, rejected 0, and removed 0 duplicates. This is deterministic offline/template generation; do not describe it as live LLM output.

## 4. Explain validation and safety (1 minute)

Open `src/synthbank/validation.py`, `quality.py`, `tools.py`, and `dedup.py`. Explain schema checks, tool allowlists, tool-result replay, policy/privacy checks, quality scoring and duplicate filtering. Emphasize that all accounts and actions are fictional.

## 5. Run the ablation studies (1 minute)

```bash
python scripts/run_ablation_studies.py
```

Open:
- `reports/ablations/ablation_results.json`
- `reports/ablations/ablation_summary.csv`

Explain that all reported ablation downstream metrics are from deterministic nearest-example retrieval, not a fine-tuned neural model.

## 6. Present the results (2 minutes)

Use `ML_CP_Final_Project_Demo.pptx` and the plots in `figures/`.

Key findings:
- Baseline task success: base policy 6.5%, manual retrieval 41.9%, synthetic retrieval 58.1%.
- Dataset-size scaling: 28%, 36%, and 52% for 5, 10, and 20 seed subsets (60, 120, and 240 examples).
- Filter thresholds all yielded 52%; all 300 candidates passed the tested thresholds.
- Corpus-level deduplication removed 0 items in this ablation run. A separate deliberate near-duplicate unit test verifies that the detector removes a constructed similar pair.
- In-distribution success was 54.5% over 44 tasks; OOD tool-recovery success was 33.3% over 6 tasks.

## 7. Show training preparation and state accurately (1 minute)

Show `data/training/chatml_train.jsonl` and `chatml_validation.jsonl`, and `train_lora.py`. Explain that the SFT/LoRA workflow is implemented, and a 42/8 train-validation split is present. Actual model training and base-vs-adapter evaluation have not been completed; no fine-tuning performance claim is made.

## 8. Show test results and limitations (1 minute)

Run:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Current verification in the packaged environment: 50 tests ran, 49 passed and one OOD robustness-threshold assertion failed (`robustness_score` was 0.2; test expected at least 0.6). Do not hide this failure. Mention it as a known issue requiring alignment of the OOD metric/test expectation.

## Closing statement

“The prototype demonstrates reproducible synthetic-data generation, validation, dataset management and benchmarked retrieval behaviour. The next research steps are live LLM generation with measured API usage, human/judge quality evaluation, stronger OOD coverage, and an executed LoRA training run with a frozen held-out evaluation.”
