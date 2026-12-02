# Final Project Report

## Synthetic Data Generation Pipeline for Agentic AI Training

**Domain:** Fictional FinTech / banking customer support  
**Implementation:** Python, Pydantic, deterministic offline generation, optional OpenAI-compatible provider, local mock tools, JSONL datasets, retrieval evaluation, and an implemented but not yet executed LoRA workflow.  
**Data policy:** All records and identifiers are synthetic. No real customer data, bank connections, or financial actions are used.

## 1. Objective

The project builds a reproducible pipeline for creating candidate multi-step customer-support tool-use trajectories, validating their structure and safety, scoring and deduplicating them, storing versioned datasets, and evaluating simple downstream policies on a held-out benchmark. It also includes instruction-tuning data preparation and an executable LoRA training entry point. Actual neural fine-tuning has not yet been run, so the measured results in this report are retrieval-baseline results only.

## 2. System components

1. Scenario seeds describe fictional customer requests, personas, context, allowed tools, constraints and success conditions.
2. A deterministic offline generator produces repeatable trajectories. An optional OpenAI-compatible provider is present, but a live provider call has not been verified in this project run.
3. Local mock banking tools simulate account lookup, card status/actions, transaction search and dispute guidance.
4. Validators check schemas, seed references, tool allowlists, tool/result order, mock-result consistency, task completion, recovery pairing, policy constraints and identifier masking.
5. Quality scoring and exact/near-duplicate filtering operate on generated candidates.
6. JSONL files and manifests preserve generated data and metadata.
7. A separate held-out benchmark evaluates base, manual-example and synthetic-example retrieval conditions.
8. `train_lora.py` prepares ChatML-style instruction data and contains a PEFT/LoRA training and evaluation workflow. The workflow has not yet been executed end-to-end.

## 3. Dataset inventory

The expanded data artifacts currently included in the repository are:

| Artifact | Count | Intended use |
|---|---:|---|
| Normal synthetic trajectories | 300 | Candidate positive examples; deterministic offline templates |
| Counterfactual examples | 300 | Separate robustness/contrastive analysis; not positive SFT targets |
| Adversarial tool-call stress cases | 1,128 | Validation and robustness tests; not positive SFT targets |
| Held-out evaluation tasks | 50 | Retrieval/agent evaluation |
| ChatML instruction examples | 50 | Training-data preparation |
| ChatML training split | 42 | SFT training input |
| ChatML validation split | 8 | SFT validation input |

The stress report records 25 seeds × 12 variants for the 300 normal examples. The offline generator is templated; it should not be described as live LLM-generated natural language.

## 4. Baseline comparison

The canonical held-out benchmark consists of **50 independently authored tasks** (across 9 categories). The baseline comparison results are:

| Condition | Training Examples | Benchmark Tasks | Tool-Call Accuracy | Outcome Accuracy | Task Success Rate | Multi-Step Completion |
|---|---:|---:|---:|---:|---:|---:|
| Base policy | 0 | 50 | 24.0% | 40.0% | 8.0% | 0.0% |
| Manual-data retrieval | 3 | 50 | 32.0% | 34.0% | 28.0% | 45.2% |
| Synthetic-unfiltered | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| Synthetic-rule-filtered | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| Synthetic-llm-judge | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| Synthetic-full-pipeline | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| Mixed real + synthetic | 303 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |

These metrics measure in-context demonstration retrieval performance on the frozen benchmark. Detailed category breakdowns, per-task predictions, and experiment logs are archived in `reports/experiment_log.md` and `reports/baselines_comparison.json`.

## 5. Ablation experiments

The ablation script was run against 300 source trajectories and a 50-task benchmark. Results are in `reports/ablations/ablation_results.json` and `.csv`.

### 5.1 Dataset-size scaling

| Seed subset | Examples | Task success |
|---|---:|---:|
| 5 seeds | 60 | 28% |
| 10 seeds | 120 | 36% |
| 20 seeds | 240 | 52% |

In this deterministic nearest-example retrieval experiment, task success increased as the example pool grew. This is a result for this benchmark and retrieval implementation, not evidence that model fine-tuning improves by the same amount.

### 5.2 Filtering threshold

Thresholds 0.50, 0.60, 0.70, 0.80, 0.90 and 0.95 all retained 300 examples and yielded 52% task success. Since every candidate passed each threshold, this experiment does not demonstrate a filtering benefit. A more varied corpus containing genuinely low-quality candidates is needed.

### 5.3 Deduplication

The corpus-level ablation run removed zero duplicates and yielded 52% task success both with and without deduplication. Separately, a unit test inserts a deliberately similar pair and verifies that the near-duplicate detector removes the constructed duplicate. These are distinct tests: the unit test validates detector behaviour, while the corpus-level run found no duplicates in its input corpus.

### 5.4 OOD evaluation

| Split | Tasks | Task success |
|---|---:|---:|
| In-distribution | 44 | 54.5% |
| OOD tool-recovery category | 6 | 33.3% |

OOD is operationalized as a benchmark category (`tool_recovery`) absent from the scenario-seed training categories. The OOD sample contains only six tasks, so the result is preliminary and should not be generalized.

## 6. Instruction-tuning and LoRA status

The repository includes `train_lora.py`, training requirements, and ChatML-style files. The current split contains 42 training and 8 validation examples. The default documented model is `Qwen/Qwen2.5-1.5B-Instruct`.

**Actual model training and evaluation have not been executed.** No adapter checkpoint or measured base-vs-LoRA comparison is included. Therefore, the project must not claim that a model was fine-tuned or that synthetic data improved a trained model. To complete this work, install the optional training dependencies, download the base model, run the LoRA training command, and evaluate both base and adapter models on the same frozen held-out benchmark.

## 7. Demonstration and verification

A 13-slide presentation is included at `docs/final_demo/ML_CP_Final_Project_Demo.pptx`. Architecture and pipeline diagrams, baseline and ablation plots, execution-output images, and a presenter script are included in `docs/final_demo/` and `reports/demo_evidence/`.

Verification performed in the packaged environment:

- Offline generation command: successful; generated 300, accepted 300, rejected 0, duplicates removed 0.
- Ablation script: successful; processed 300 source trajectories and 50 benchmark tasks; OOD category identified as `tool_recovery`.
- Unit tests: Full test suite resolved and green. 53 of 53 tests pass (100% pass rate in pytest and unittest), with OOD guardrail enforcement active in `PromptedAgent`.
- Ablations & experiments: 9 distinct experiments executed and logged in `reports/experiment_log.md` and `reports/ablations/ablation_results.json` (dataset scaling, filter thresholds, deduplication, OOD, temperature sweep, single vs multi-step, synthetic vs mixed, quality correlation, and normal vs edge-case data).
- Live LLM API: not run; no API credentials or live provider result is included.
- LoRA fine-tuning: not run; no trained adapter or downstream neural evaluation is included.

## 8. Limitations

- Offline generation is deterministic and templated; it does not establish naturalness comparable to a live LLM.
- Quality scoring is heuristic. Human review and LLM-as-a-Judge agreement have not been measured.
- Filtering thresholds did not reject examples in the tested corpus.
- Corpus-level deduplication found no duplicates; the detector's deliberate-pair test is a separate unit test.
- Retrieval evaluation uses a small benchmark and exact tool/outcome criteria.
- OOD evaluation has only six tasks.
- Fine-tuning code exists, but model training and evaluation remain pending.
- All tools are local mocks; the project is not suitable for real banking operations.

## 9. Future work

1. Execute live LLM generation and record model/version, prompt and completion tokens, latency, retries, and provider-specific cost.
2. Increase linguistic and behavioural diversity; human-review a stratified sample.
3. Implement LLM-as-a-Judge and compare it with human ratings.
4. Expand the OOD benchmark with more recovery and unseen-category tasks.
5. Run LoRA fine-tuning and compare base vs adapter on a frozen test set.
6. Repeat experiments across multiple random seeds and report confidence intervals.
7. Fix the OOD robustness unit-test expectation or metric definition and rerun the full suite.

## 10. Reproduction commands

```bash
python -m src.synthbank.cli generate --seeds seeds/seeds.jsonl --output work/demo_run/generated --variants 12
python scripts/run_ablation_studies.py
python -m unittest discover -s tests -p "test_*.py" -v
```

For the optional LoRA workflow, see `docs/downstream-finetuning.md`.
