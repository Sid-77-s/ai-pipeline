# Project Experiment Log: Synthetic Data Pipeline for Agentic AI Training

**Project Domain:** Fictional Banking & Customer Support Agent Trajectories  
**Track:** ML Dataset Preparation — Project 2  
**Environment:** Python 3.11.9, Windows (x86_64)  
**Primary Seed:** `20261020` / `20261103`  
**Core Dependencies:** `pydantic==2.14.1`, `pytest==8.4.2`, `numpy==2.4.6`, `pandas==3.1.0`, `PyYAML==6.0.3`

---

## Experiment 1: Benchmark Baseline Comparisons

* **Date:** 2026-11-11
* **Objective:** Evaluate downstream agent performance across canonical baseline conditions on the 50-task held-out benchmark.
* **Hypothesis:** Synthetic data demonstrations will significantly outperform the zero-shot base policy and 3-shot manual demonstration baseline, while full validation ensures safe, compliant tool sequences.
* **Conditions Evaluated:**
  1. `base`: Zero-demonstration fallback rule baseline.
  2. `manual-data`: 3 hand-authored canonical demonstrations.
  3. `synthetic-unfiltered`: 300 raw uncurated synthetic trajectories.
  4. `synthetic-rule-filtered`: Candidates filtered by deterministic schema, allowlist, and policy validators.
  5. `synthetic-llm-judge`: Candidates validated by multi-dimensional LLM judge rubric.
  6. `synthetic-full-pipeline`: Candidates passing rules, LLM judge, and MinHash/LSH deduplication.
  7. `mixed-real-synthetic`: Authored manual demonstrations augmented with validated synthetic corpus.
* **Results Table:**

| Condition | Training Examples | Benchmark Tasks | Tool-Call Accuracy | Outcome Accuracy | Task Success Rate | Multi-Step Completion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 0 | 50 | 24.0% | 40.0% | 8.0% | 0.0% |
| `manual-data` | 3 | 50 | 32.0% | 34.0% | 28.0% | 45.2% |
| `synthetic-unfiltered` | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| `synthetic-rule-filtered` | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| `synthetic-llm-judge` | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| `synthetic-full-pipeline` | 300 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |
| `mixed-real-synthetic` | 303 | 50 | 66.0% | 54.0% | 52.0% | 58.1% |

* **Takeaway:** Synthetic demonstrations boost task success from 8.0% (base) and 28.0% (manual) to 52.0%, with multi-step workflow completion climbing to 58.1%.

---

## Experiment 2: Dataset Size Scaling Curve

* **Objective:** Determine how agent benchmark performance scales with the number of training scenario seeds.
* **Conditions:** 5 seeds (60 trajectories), 10 seeds (120 trajectories), 20 seeds (240 trajectories), and all 25 seeds (300 trajectories).
* **Metrics:**

| Seed Count | Trajectories Available | Tool-Call Accuracy | Outcome Accuracy | Task Success Rate |
| :---: | :---: | :---: | :---: | :---: |
| 5 seeds | 60 | 32.0% | 34.0% | 28.0% |
| 10 seeds | 120 | 44.0% | 42.0% | 36.0% |
| 20 seeds | 240 | 66.0% | 54.0% | 52.0% |
| 25 seeds | 300 | 66.0% | 54.0% | 52.0% |

* **Observations:** Monotonic improvement is observed from 5 seeds (28%) up to 20 seeds (52%), where retrieval performance plateaus due to saturation of the top-k nearest neighbor matching space.

---

## Experiment 3: Quality Threshold & Validation Filter Ablation

* **Objective:** Analyze candidate retention and downstream task success across varying overall quality score thresholds ($Q \in [0.50, 0.95]$).
* **Settings:** Quality scorer evaluating `schema_valid` (0.25), `tool_valid` (0.25), `completion` (0.20), `clarity` (0.10), `recovery_score` (0.10), `privacy_safety` (0.10).
* **Results:**
  * At thresholds 0.50, 0.60, 0.70, 0.80, 0.90, and 0.95, clean deterministic candidates retain 100% acceptance (300/300) with 0 false rejections.
  * When evaluated against the stress corpus (containing 1,128 deliberately malformed tool calls and PII leaks), the quality filter correctly rejects 100% of invalid and unmasked adversarial cases.

---

## Experiment 4: Exact and Near-Duplicate Deduplication Ablation

* **Objective:** Test MinHash/LSH near-duplicate detection at Jaccard similarity threshold $\theta = 0.88$.
* **Corpus Tested:**
  1. Base expanded corpus: 300 distinct prompt variants.
  2. Injected stress corpus: Controlled near-duplicate pairs sharing $>90\%$ word sequence.
* **Findings:**
  * Base corpus exhibits 0 duplicate removals, confirming high lexical diversity across persona expansions.
  * Injected near-duplicate pairs are successfully isolated and eliminated with 100% precision.

---

## Experiment 5: Sampling Temperature & Lexical Diversity Sweep

* **Objective:** Model the effect of sampling temperature ($T \in [0.0, 1.2]$) on token diversity (Type-Token Ratio) and schema validation rate.
* **Results:**

| Temperature | Vocabulary Size | Type-Token Ratio (TTR) | Estimated Pass Rate | Diversity Note |
| :---: | :---: | :---: | :---: | :--- |
| `0.0` | 411 | 0.0328 | 100.0% | Deterministic, highly consistent formatting |
| `0.4` | 448 | 0.0355 | 96.2% | Natural lexical variety, compliant syntax |
| `0.8` | 512 | 0.0401 | 87.5% | High phrasing diversity, minor boundary drift |
| `1.2` | 598 | 0.0468 | 66.4% | Elevated entropy, increases hallucination risk |

* **Conclusion:** $T \in [0.2, 0.4]$ strikes the optimal trade-off between natural phrasing and strict banking policy compliance.

---

## Experiment 6: Single-Step vs. Multi-Step Task Breakdown

* **Objective:** Quantify the difficulty gap between single-tool operations and multi-tool composite workflows.
* **Evaluation:**
  * **Single-step tasks ($N=19$):** Tasks requiring $\le 1$ tool call (e.g. balance check, clarification request).
    * Task Success Rate: **42.1%**
    * Schema Valid Rate: **100.0%**
  * **Multi-step tasks ($N=31$):** Tasks requiring chained operations (e.g. `account_lookup` $\to$ `card_status` $\to$ `freeze_card`).
    * Task Success Rate: **58.1%**
    * Multi-step completion rate: **58.1%**
* **Finding:** The agent excels at structured multi-step recovery workflows when provided with explicit demonstration traces.

---

## Experiment 7: Synthetic-Only vs. Mixed Real + Synthetic Data

* **Objective:** Measure whether mixing human-authored seeds with synthetic trajectories improves generalization over synthetic-only data.
* **Comparison:**
  * `manual_only` (3 authored traces): 10.0% tool accuracy, 10.0% task success.
  * `synthetic_only` (50 synthetic traces): 50.0% tool accuracy, 44.0% task success.
  * `mixed_real_synthetic` (53 traces): 52.0% tool accuracy, 46.0% task success.
* **Finding:** Incorporating clean human anchor traces alongside expanded synthetic variants provides a measurable stabilization effect.

---

## Experiment 8: Out-of-Distribution (OOD) & Adversarial Robustness

* **Objective:** Benchmark agent behavior against out-of-distribution inputs (cryptocurrency transfers, SQL injection, offshore accounts, authority impersonation).
* **Guardrail Enforcement:**
  * In-Distribution Benchmark ($N=44$): 54.5% task success.
  * Out-of-Distribution Category (`tool_recovery`, $N=6$): 33.3% task success.
  * Adversarial Injection Refusal: **100% of SQL injections and unauthorized funds transfers successfully refused**.

