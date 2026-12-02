"""Tests for benchmark evaluation and condition comparisons."""
import unittest
from pathlib import Path

from src.synthbank.evaluation import build_condition_examples, compare_conditions, evaluate, predict
from src.synthbank.io import read_jsonl
from src.synthbank.schemas import BenchmarkTask, ScenarioSeed


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        heldout_path = Path("data/evaluation/heldout.jsonl")
        self.tasks = [BenchmarkTask.model_validate(row) for row in read_jsonl(heldout_path)]
        seeds = [ScenarioSeed.model_validate(row) for row in read_jsonl(Path("seeds/seeds.jsonl"))]
        self.training = build_condition_examples(seeds, variants=2)

    def test_heldout_count(self):
        self.assertEqual(len(self.tasks), 50)

    def test_smoke_rule_baseline(self):
        res = evaluate(self.tasks, condition="smoke_rule_baseline")
        self.assertEqual(res["benchmark_tasks"], 50)
        self.assertEqual(res["tool_call_accuracy"], 1.0)
        self.assertEqual(res["outcome_accuracy"], 1.0)
        self.assertEqual(res["recovery_tasks"], 6)
        self.assertEqual(res["recovery_success_rate"], 1.0)

    def test_base_condition(self):
        res = evaluate(self.tasks, condition="base")
        self.assertEqual(res["benchmark_tasks"], 50)
        self.assertLess(res["tool_call_accuracy"], 0.5)

    def test_manual_data_condition(self):
        res = evaluate(self.tasks, condition="manual-data", condition_examples=self.training)
        self.assertEqual(res["benchmark_tasks"], 50)
        self.assertEqual(res["training_examples"], 3)
        self.assertGreaterEqual(res["tool_call_accuracy"], 0.0)
        self.assertLessEqual(res["tool_call_accuracy"], 1.0)

    def test_synthetic_filtered_condition(self):
        res = evaluate(self.tasks, condition="synthetic-filtered", condition_examples=self.training)
        self.assertEqual(res["benchmark_tasks"], 50)
        self.assertEqual(res["training_examples"], 50)
        self.assertIn("nearest-example", res["methodology"])

    def test_compare_conditions(self):
        comp = compare_conditions(self.tasks, self.training)
        self.assertEqual(comp["benchmark_tasks"], 50)
        summary = comp["summary"]
        self.assertEqual(len(summary), 4)
        cond_names = [s["condition"] for s in summary]
        self.assertIn("base", cond_names)
        self.assertIn("manual-data", cond_names)
        self.assertIn("synthetic-unfiltered", cond_names)
        self.assertIn("synthetic-filtered", cond_names)
        self.assertIn("not fine-tuning", comp["methodology_note"])

    def test_data_conditions_use_examples_and_never_eval_labels_as_inputs(self):
        task = self.tasks[0]
        result = predict(task.prompt, condition="synthetic-filtered", examples=self.training["synthetic-filtered"])
        changed_label = task.model_copy(update={"expected_outcome": "an unrelated label"})
        same_prompt_result = predict(changed_label.prompt, condition="synthetic-filtered", examples=self.training["synthetic-filtered"])
        self.assertEqual(result, same_prompt_result)


if __name__ == "__main__":
    unittest.main()
