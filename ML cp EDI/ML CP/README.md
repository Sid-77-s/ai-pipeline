# Synthetic Banking Support Data Pipeline

A small research project for building synthetic customer-support conversations with tool-use traces. The current example domain is fictional retail banking: card support, account questions, disputes, privacy boundaries, and recovery after a mock tool failure.

The project focuses on the data pipeline: generate candidate traces, validate them, filter duplicates, save a versioned dataset, and evaluate downstream agent performance. An executable LoRA fine-tuning workflow (`train_lora.py`) and ChatML instruction splits are included for downstream model training. All accounts and transactions are fictional, and every banking tool is an in-memory mock.

## Start here

You need Python 3.10 or newer. From PowerShell, open this folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Generate the offline dataset:

```powershell
python -m src.synthbank.cli generate --seeds seeds/seeds.jsonl --output data/generated --variants 12
```

Compare the four documented conditions on the independent benchmark:

```powershell
python -m src.synthbank.cli compare --benchmark data/evaluation/heldout.jsonl --seeds seeds/seeds.jsonl --variants 12 --output reports/baselines_comparison.json
```

The generated trajectories and their manifest are written beneath `data/generated/v1/`. Generation is deterministic and works without an API key or network access. Generated run folders are intentionally excluded from Git; retain the manifest and dataset from any run you use in a report.

Run the tests:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

If Windows blocks Python’s default temporary directory, set the test temp folder to a writable location inside the project before running tests:

```powershell
$env:TEMP = Join-Path (Get-Location) 'work/test-temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
python -m unittest discover -s tests -p "test_*.py" -v
```

## How the pieces fit together

1. Scenario seeds in `seeds/seeds.jsonl` describe a fictional request, context, allowed tools, constraints, and success conditions.
2. A provider creates a candidate trajectory. The default provider is deterministic and offline; an optional OpenAI-compatible adapter is available for controlled experiments.
3. Validators check schemas, tool permissions, seed references, tool results against the mock bank, task completion, recovery, policy, and privacy.
4. Accepted traces receive component quality scores and pass through exact and near-duplicate checks.
5. Versioned JSONL data and a manifest record the run configuration, counts, and checksums.
6. The comparison command evaluates a simple no-example policy and nearest-example retrieval conditions on a separate 31-task benchmark.

The implementation is organized so new domains, providers, tools, or validation rules can be added without replacing the core pipeline:

| Area | Location |
|---|---|
| Seed, trajectory, and benchmark contracts | `src/synthbank/schemas.py` |
| Fictional local banking tools | `src/synthbank/tools.py` |
| Offline and optional API providers | `src/synthbank/generation.py` |
| Validation, scoring, and deduplication | `src/synthbank/validation.py`, `quality.py`, `dedup.py` |
| Benchmark baselines | `src/synthbank/evaluation.py` |
| Command-line entry points | `src/synthbank/cli.py` |
| Authored examples and held-out tasks | `seeds/` and `data/evaluation/` |

For a tour of the design and current research limits, see [the project walkthrough](docs/walkthrough.md). The delivery scope and optional second-week work are in [the project plan](docs/one-week-plan.md). The measured results and provisional acceptance checklist are in [the final report](reports/final_report.md).

## Current snapshot

The repository contains 25 scenario seeds and 50 held-out benchmark tasks. The offline generator produces 300 normal trajectories (25 seeds × 12 variants). On the 50-task independent benchmark, task success is 8.0% for the base policy, 28.0% for retrieval with 3 manual examples, and 52.0% for retrieval with synthetic corpus demonstrations (multi-step workflow completion reaching 58.1%).

The project also provides ChatML dataset preparation splits (`data/training/`) and an executable LoRA fine-tuning module (`train_lora.py`) for downstream PEFT instruction training on compatible hardware. Full ablation studies, temperature sweeps, and baseline tables are archived in `reports/experiment_log.md` and `reports/final_report.md`.

## Optional OpenAI-compatible provider

The API adapter is disabled by default. To use it, configure the provider and model in `configs/models.yaml` and provide `OPENAI_API_KEY` through the shell environment. Never put credentials in configuration files or source control. The adapter generates candidate text only: it cannot access tools, and proposed tool results are checked against the local mock bank. No live provider run is included in the checked-in evaluation.

## Adding to the project

- Add new scenarios to `seeds/seeds.jsonl`; use fictional identifiers and explicit objectives, available tools, and success criteria.
- Add or change tool behavior in `src/synthbank/tools.py`, then cover it in `tests/test_tools.py` and the relevant validation tests.
- Keep benchmark tasks in `data/evaluation/heldout.jsonl` separate from generation examples. Do not use expected labels as predictor inputs or tune against the held-out set.
- Add tests alongside changes, then run the full test command above.
- Update the report when measurements change. State the benchmark size, method, and limitations with every score.

## Project files

```text
configs/                 Provider settings
data/evaluation/         Independent held-out benchmark
docs/                    Walkthrough, delivery plan, and handoff
reports/                 Evaluation outputs and final report
seeds/                   Authored synthetic scenario specifications
src/synthbank/           Pipeline implementation
tests/                   Unit and integration tests
```

The course grading rubric was not available when this report was prepared. The final report includes a provisional checklist inferred from the project guide; confirm it against the official rubric when one is provided.

## Safety and research boundaries

Use synthetic data only. Do not add real customer records, connect the tools to a bank, or represent mock actions as actual financial operations. Do not claim production readiness, generalization, or fine-tuning gains from the current baselines.


## Expanded diversity and robustness dataset

Generate a 300-example corpus (25 seeds × 12 variants), 300 counterfactual examples, and a separate adversarial tool-call set:

```bash
python scripts/build_stress_dataset.py --variants 12
```

Outputs:
- `data/expanded/trajectories_unfiltered.jsonl` — 300 normal synthetic trajectories.
- `data/expanded/trajectories_deduplicated.jsonl` — normal corpus after exact and near-duplicate filtering.
- `data/expanded/counterfactuals.jsonl` — 300 labelled counterfactual examples.
- `data/adversarial/tool_call_stress.jsonl` — deliberately malformed traces (missing arguments/results, unauthorized tool names, and incorrect ordering). Keep these out of the clean training corpus; use them to test validators and agent robustness.
- `data/expanded/stress_report.json` — counts and a deliberate near-duplicate removal check.

The offline generator now rotates through 13 customer communication personas and adds more conversational phrasing. Ambiguity-category seeds receive underspecified requests designed to elicit clarification. Existing failure seeds exercise timeout, already-frozen-card, and verification-required recovery paths. The adversarial corpus adds intentionally incorrect/incomplete tool-call traces. Counterfactuals and adversarial cases are kept separate so invalid traces are not accidentally treated as high-quality training targets.

For live LLM natural-language generation, select the OpenAI-compatible provider in `configs/models.yaml` and configure `OPENAI_API_KEY`; the 300-example offline run is deterministic and does not incur API cost. To target a different corpus size, use `--variants N` (25 × N candidates).

## Downstream agent fine-tuning (LoRA)

The project includes a real supervised fine-tuning workflow in `train_lora.py`. It
converts clean trajectories into instruction/chat records, creates a reproducible
train/validation split, trains a PEFT LoRA adapter, and evaluates both the pretrained
base model and adapter on the held-out benchmark. This is separate from the existing
nearest-example retrieval baseline.

Quick start:

```bash
python train_lora.py prepare
pip install -r requirements-training.txt
python train_lora.py train
python train_lora.py evaluate --output reports/base_model_downstream.json
python train_lora.py evaluate --adapter data/training/adapter --output reports/lora_model_downstream.json
```

See [`docs/downstream-finetuning.md`](docs/downstream-finetuning.md) for data policy,
GPU setup, evaluation interpretation, and limitations. A successful code setup is not
evidence of a completed training run; populate results only after executing training
and evaluation on your hardware.

## Reproducible ablation studies

Run the four recommended experiments from the repository root:

```bash
python scripts/run_ablation_studies.py
```

Outputs are written to `reports/ablations/`:

- `ablation_results.json` — full metrics and methodology notes.
- `ablation_summary.csv` — flat table for plots and spreadsheet analysis.

The runner evaluates (1) dataset-size scaling with 5/10/20 seed subsets,
(2) quality-filter thresholds from 0.50 to 0.95, (3) the same accepted corpus
with and without deduplication, and (4) category-held-out OOD performance.
OOD categories are defined as benchmark categories absent from the training
seed categories; inspect the report to verify that the OOD slice is non-empty.

**Interpretation:** These results use the project's deterministic nearest-example
retrieval baseline. They are useful pipeline ablations, but they are not results
from a fine-tuned LLM. Use the same held-out benchmark for all conditions and do
not tune thresholds against its labels.

## Final project demonstration pack

The presentation and submission materials are in `docs/final_demo/`:
- `ML_CP_Final_Project_Demo.pptx` — final presentation.
- `DEMO_SCRIPT.md` — live demo runbook and speaker notes.
- `FINAL_SUBMISSION_CHECKLIST.md` — deliverable and verification checklist.
- `figures/` — architecture, flowchart and experiment plots.

Execution output captures are in `reports/demo_evidence/`. See `reports/final_report.md` for the current results and limitations. The measured downstream comparisons are retrieval-baseline results; LoRA training and live API generation have not yet been executed.
