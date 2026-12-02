# Project Walkthrough: Synthetic Banking Support Data Pipeline

## 1. Objective

This prototype asks whether synthetic, multi-step customer-support tool traces can be generated and prepared in a controlled way for agent-training experiments. The domain is fictional retail banking support. The current project demonstrates the generation and preparation pipeline, plus a small nearest-example evaluation baseline; it does not fine-tune a language model.

## 2. Pipeline

```mermaid
flowchart LR
  A[20 authored scenario seeds] --> B[Offline or OpenAI-compatible generator]
  B --> C[Raw trajectory candidates]
  C --> D[Schema, tool, result, privacy, policy, and completion checks]
  D --> E[Rule quality score and acceptance threshold]
  E --> F[Exact and near-duplicate filtering]
  F --> G[Versioned JSONL dataset and manifest]
  G --> H[Nearest-example retrieval baseline]
  I[Separate 31-task benchmark] --> H
```

The benchmark file is not imported by generation or training-example construction. Evaluation code passes only each task's prompt to the predictor; expected labels are used by the scorer afterward.

## 3. Contracts and tools

`ScenarioSeed` includes an objective, fictional context, persona, allowed tools, constraints, success criteria, known failure modes, difficulty, required steps, distractors, and category/failure metadata. `Trajectory` contains the user request, ordered plan/tool/result/failure/recovery/final events, provider/run metadata, validation findings, and component quality scores.

The in-memory mock bank supports account lookup, card status/freeze/unfreeze/replacement, transaction search, dispute guidance, balance/statement summary, and identity verification. Account, card, and transaction references are checked against the seed and masked in responses. No connector or mock tool has access to external banking services.

## 4. Generation modes

The default offline provider deterministically expands each seed into persona and wording variants. It creates explicit error/recovery traces for configured failure seeds. The optional OpenAI-compatible provider sends the synthetic seed to a chat-completions endpoint and parses a JSON candidate. It cannot call tools. Validators replay each proposed call against the mock bank and reject tool results that differ from deterministic mock outputs. The provider is covered with mocked unit tests; no live endpoint run is included in this project report.

## 5. Validation, deduplication, and scoring

Validation checks that tool names are both globally known and allowed for the seed; arguments reference only the seed's account/card/transaction; account lookup comes first; each call is paired and ordered with a matching result; results match the mock bank; failure/recovery events pair correctly; final answers satisfy the scenario objective; and account, card, and transaction identifiers are masked. It also flags policy contradictions and unusually long or repetitive answers.

The quality score combines schema/tool validity, task completion, clarity, recovery, and privacy/consistency signals. It is an automated heuristic, not a human evaluation. Accepted examples are deduplicated using a normalized exact hash followed by character-trigram Jaccard similarity over request and answer when tool sequences match. Both removal counts are recorded.

## 6. Data and manifest

The current seed file has 20 scenarios. With 3 variants each, the recorded offline run generated 60 candidates, accepted all 60, and removed no exact or near duplicates. Its manifest includes the run ID, provider/config, SHA-256, Python version, estimated throughput/token counts, quality distribution, category/persona/tool-sequence coverage, request-token diversity, and the recovery-only score summary. Offline estimated cost is zero; API cost is unknown unless model-specific rates are supplied.

## 7. Evaluation design and result

There are 31 separately authored held-out tasks, including one recovery task. The benchmark reports exact tool-sequence accuracy, outcome accuracy, combined task success, multi-step completion, schema-valid tool rate, recovery success, and category breakdowns.

The comparison uses four transparent conditions:

1. **Base policy:** no examples; a simple fixed policy baseline.
2. **Manual data:** nearest-example retrieval over the first three authored seed traces.
3. **Synthetic unfiltered:** the same nearest-example algorithm over all generated traces.
4. **Synthetic filtered:** nearest-example retrieval over traces that passed the pipeline's validator, score threshold, and deduplicator.

| Condition | Training examples | Tool-call accuracy | Outcome accuracy | Task success |
|---|---:|---:|---:|---:|
| Base policy | 0 | 19.4% | 45.2% | 6.5% |
| Manual data | 3 | 48.4% | 45.2% | 41.9% |
| Synthetic unfiltered | 60 | 71.0% | 58.1% | 58.1% |
| Synthetic filtered | 60 | 71.0% | 58.1% | 58.1% |

The synthetic conditions are equal because every candidate in this deterministic run passed filters and no duplicates were removed. The observed difference between manual and synthetic retrieval is a small benchmark result for a simple retrieval rule; it does not prove that synthetic data improves a fine-tuned or production agent. The single recovery task is too small to support a broad recovery claim.

## 8. Reproduce

From `D:\ML INdustry`, install Pydantic 2, then run:

```powershell
python -m src.synthbank.cli generate --seeds seeds/seeds.jsonl --output data/generated --variants 3
python -m src.synthbank.cli compare --benchmark data/evaluation/heldout.jsonl --seeds seeds/seeds.jsonl --variants 3 --output reports/baselines_comparison.json
python -m unittest discover -s tests -p "test_*.py" -v
```

Generated datasets are ignored by Git because they can grow. Keep configs and code in version control; preserve the manifest for each run you report.

## 9. Limitations and next improvements

- The offline provider is templated and produces mostly valid traces; it does not model the diversity or error rate of a live LLM generator.
- The 31-task benchmark is small and was authored separately from the generation pipeline, but should be expanded and reviewed by another person before final research claims.
- The retrieval baseline is not fine-tuning. A future study should evaluate a real agent/model with fixed prompts, repeated runs, independent training/validation/test splits, and an ablation of filtered versus unfiltered data.
- Quality scoring and policy checks are deterministic heuristics. Human review of a sample and judge-human agreement are not yet measured.
- Provider cost is not estimated without endpoint-specific pricing. No live provider call is included in the current checks.
- All data is synthetic and all tools are local mock functions; results say nothing about real banking readiness.
