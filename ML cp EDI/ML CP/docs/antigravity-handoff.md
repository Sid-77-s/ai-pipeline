# Project handoff: synthetic banking-support data pipeline

## Current status

The one-week MVP is implemented in `D:\ML INdustry`. The project guide is the PDF at the repository root. The project uses fictional data and in-memory tools only. Do not connect to banking services or use real customer records.

The repository now contains 20 authored scenario seeds and a separate 31-task held-out benchmark. The offline run generated 60 trajectories from 20 seeds × 3 variants: all 60 passed the automated validation/quality gate and no exact or near duplicates were removed. All generated data is versioned under `data/generated/v1/` and ignored by Git.

The current benchmark comparison is a deterministic nearest-example retrieval study, not model fine-tuning. Results: base policy 6.5% task success; manual examples 41.9%; synthetic unfiltered 58.1%; synthetic filtered 58.1%. The synthetic conditions tie because every generated candidate passed and no duplicates were removed. Recovery is represented by one held-out task, so its score is only a smoke check. These results are not evidence of production readiness or generalization.

The optional OpenAI-compatible chat-completions adapter is implemented and unit-tested with mocked HTTP responses. No API key or live provider call was used. The offline provider remains the default and can reproduce the demo without a key or network.

## What is implemented

- Pydantic seed, trajectory, and benchmark schemas.
- Deterministic synthetic generator and optional configurable OpenAI-compatible provider.
- Fictional mock bank tools; tool results are replayed and checked against deterministic mock outputs.
- Schema, tool allowlist, reference consistency, policy, privacy, completion, and recovery validation.
- Component scoring, exact/near duplicate filtering, run manifests, versioned JSONL output, and baseline comparison.
- 44 automated unit tests pass. On Windows, set `TEMP` and `TMP` to a writable folder under the project before running tests; the default system temp directory may be blocked by the managed environment.

## Reproduce

From PowerShell in the project folder:

```powershell
python -m src.synthbank.cli generate --seeds seeds/seeds.jsonl --output data/generated --variants 3
python -m src.synthbank.cli compare --benchmark data/evaluation/heldout.jsonl --seeds seeds/seeds.jsonl --variants 3 --output reports/baselines_comparison.json
$env:TEMP = (Join-Path (Get-Location) 'work/test-temp')
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
python -m unittest discover -s tests -p 'test_*.py' -v
```

## If continuing into the optional second week

1. Expand the independently authored benchmark to 50 tasks, with multiple recovery and ambiguity cases, then freeze it before any further tuning.
2. Have a human review a stratified sample of generated traces and document disagreements with the automated scores.
3. Run an API-backed generation only if the project owner supplies a provider endpoint and key through environment variables; record provider/model, latency, token use, and cost where known.
4. If claiming agent-training benefit, fine-tune or otherwise evaluate an actual agent using fixed splits, repeated runs, and a predeclared rubric. Keep this separate from the current retrieval result.
5. Re-run tests and commands above, inspect changed files, and update `reports/final_report.md` with measured results and limitations.

Do not overwrite the guide, seeds, benchmark, or generated version history. Review files before editing because project state may have advanced after this handoff was written.
