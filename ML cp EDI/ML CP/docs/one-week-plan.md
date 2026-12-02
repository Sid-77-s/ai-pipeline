# Delivery plan: one week, with a two-week extension

## Week 1: working academic MVP

- **Day 1:** agree task taxonomy, seed/trajectory contracts, baseline and held-out task rubric.
- **Day 2:** implement deterministic offline generation and fictional mock tool APIs.
- **Day 3:** add schema/tool/completion validators and rejection reasons.
- **Day 4:** exact dedup, component quality scores, run logging and versioned JSONL manifest.
- **Day 5:** independent benchmark runner and deterministic mock-agent baseline.
- **Day 6:** error analysis, edge cases, benchmark coverage, cost/throughput reporting.
- **Day 7:** documentation, reproducible demo, limitations, handoff/report.

## If extended to two weeks

- **Week 2, first half:** add an optional OpenAI-compatible provider adapter, retries, rate-limit handling, latency/token accounting, and a small provider comparison. Secrets come from environment variables only.
- **Week 2, second half:** near-duplicate similarity (start with normalized text; embeddings optional), diversity analysis, stronger recovery/contradiction checks, packaging, and ablations. Re-freeze data versions before the final benchmark run.

## Research guardrails

Do not generate from, train on, or tune against the held-out benchmark. Report its size and how it was authored. A deterministic offline score proves pipeline behavior, not real-world banking competence. Never use customer records, real account identifiers, or live financial APIs.
