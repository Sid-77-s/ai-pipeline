"""End-to-end tests for CLI commands."""
import json
import tempfile
import unittest
from pathlib import Path

from src.synthbank.cli import generate, read_flat_config, run_comparison, run_evaluation


class TestCLI(unittest.TestCase):
    def test_read_flat_config(self):
        cfg = read_flat_config(Path("configs/models.yaml"))
        self.assertEqual(cfg["provider"], "offline")
        self.assertIn("model_alias", cfg)

    def test_generate_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_root = Path(tmp_dir)
            data_path = generate(
                seeds_path=Path("seeds/seeds.jsonl"),
                output_root=out_root,
                variants=2,
                config_path=Path("configs/models.yaml"),
                near_dup_threshold=0.88,
            )
            self.assertTrue(data_path.exists())
            manifest_path = data_path.parent / "manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["seed_count"], 25)
            self.assertEqual(manifest["counts"]["generated_count"], 50)
            self.assertEqual(manifest["counts"]["accepted_before_dedup"], 50)
            self.assertEqual(manifest["counts"]["final_count"], 50)
            self.assertIn("timing_and_throughput", manifest)
            self.assertIn("quality_distribution", manifest)

    def test_run_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "eval.json"
            run_evaluation(
                benchmark_path=Path("data/evaluation/heldout.jsonl"),
                output_path=out_file,
                condition="smoke_rule_baseline",
            )
            self.assertTrue(out_file.exists())
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(data["benchmark_tasks"], 50)
            self.assertEqual(data["tool_call_accuracy"], 1.0)

    def test_run_comparison(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "comp.json"
            run_comparison(
                benchmark_path=Path("data/evaluation/heldout.jsonl"),
                output_path=out_file,
            )
            self.assertTrue(out_file.exists())
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(data["benchmark_tasks"], 50)
            self.assertEqual(len(data["summary"]), 4)


if __name__ == "__main__":
    unittest.main()
