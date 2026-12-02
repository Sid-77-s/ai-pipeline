# Ablation run interpretation

Generated with `python scripts/run_ablation_studies.py` from the 300-record
expanded offline corpus and the 50-task held-out benchmark.

Observed in this run:

- Dataset scaling used 60, 120, and 240 eligible examples from 5, 10, and 20
  seeds respectively. Retrieval task-success rates were 0.28, 0.36, and 0.52.
- All 300 trajectories passed the validity and quality gates at thresholds
  0.50 through 0.95. Therefore this corpus does not contain enough low-scoring
  examples to reveal a quality-threshold trade-off.
- No exact or near duplicates were found in the accepted 300-record corpus at
  the configured deduplication threshold. Therefore with/without-dedup metrics
  are identical in this run. This is a meaningful diagnostic, not evidence that
  deduplication never matters.
- The seed data cover eight benchmark categories. `tool_recovery` is absent from
  training seed categories and forms a six-task category-held-out OOD slice.
  The in-distribution slice has 44 tasks.
- Retrieval task-success was 0.545 on the in-distribution slice and 0.333 on
  the category-held-out OOD slice.

All results are for a deterministic nearest-example retrieval baseline. They
must not be presented as fine-tuned LLM performance. The OOD estimate is based
on only six tasks and should be treated as preliminary. Add more independently
authored tool-recovery benchmark tasks before making strong generalization claims.
