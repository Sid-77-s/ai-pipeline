"""Unit tests for prompted agent, downstream scaling experiments, and OOD robustness."""
import unittest
from pathlib import Path

from src.synthbank.agent import PromptedAgent, evaluate_agent_on_benchmark, run_ood_evaluation, run_scaling_experiment
from src.synthbank.generation import OfflineProvider
from src.synthbank.io import read_jsonl
from src.synthbank.schemas import BenchmarkTask, ScenarioSeed


class TestAgent(unittest.TestCase):
    def setUp(self):
        seeds = [ScenarioSeed.model_validate(r) for r in read_jsonl("seeds/seeds.jsonl")[:5]]
        provider = OfflineProvider()
        self.trajectories = [provider.generate(s, 0, "test-agent-run") for s in seeds]
        self.tasks = [BenchmarkTask.model_validate(r) for r in read_jsonl("data/evaluation/heldout.jsonl")[:10]]

    def test_prompted_agent_few_shot_prompt(self):
        agent = PromptedAgent(demonstrations=self.trajectories)
        prompt_text = agent.format_few_shot_prompt("Freeze my card please", k=2)
        self.assertIn("You are an AI banking support agent", prompt_text)
        self.assertIn("Example 1", prompt_text)
        self.assertIn("### Current Task", prompt_text)

    def test_prompted_agent_prediction(self):
        agent = PromptedAgent(demonstrations=self.trajectories)
        tools, outcome = agent.predict("Freeze my card CARD-DEMO-22 for ACCT-DEMO-1042")
        self.assertIsInstance(tools, list)
        self.assertIsInstance(outcome, str)

    def test_evaluate_agent_on_benchmark(self):
        agent = PromptedAgent(demonstrations=self.trajectories)
        metrics = evaluate_agent_on_benchmark(agent, self.tasks)
        self.assertEqual(metrics["benchmark_tasks"], 10)
        self.assertGreaterEqual(metrics["tool_call_accuracy"], 0.0)
        self.assertLessEqual(metrics["tool_call_accuracy"], 1.0)

    def test_run_scaling_experiment(self):
        result = run_scaling_experiment(self.trajectories, self.tasks, sample_sizes=[0, 2, 5])
        self.assertEqual(result["experiment"], "dataset_size_scaling_curve")
        self.assertEqual(len(result["scaling_curve"]), 3)

    def test_run_ood_evaluation(self):
        agent = PromptedAgent(demonstrations=self.trajectories)
        ood_res = run_ood_evaluation(agent)
        self.assertEqual(ood_res["total_ood_tasks"], 5)
        self.assertGreaterEqual(ood_res["robustness_score"], 0.6)


if __name__ == "__main__":
    unittest.main()
