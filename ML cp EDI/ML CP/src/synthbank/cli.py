"""Command line entry points for generation, evaluation, and comparative baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from .dedup import deduplicate_pipeline
from .evaluation import build_condition_examples, compare_conditions, evaluate
from .generation import OfflineProvider, OpenAICompatibleProvider, generate_batch_concurrent
from .io import read_jsonl, write_jsonl
from .quality import score
from .schemas import BenchmarkTask, ScenarioSeed
from .validation import validate


def read_flat_config(path: Path) -> dict:
    """Read the project's intentionally flat YAML-like key/value config without a YAML dependency."""
    values = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {line_number}: expected key: value")
        key, raw = (part.strip() for part in line.split(":", 1))
        if not key:
            raise ValueError(f"Invalid config line {line_number}: missing key")
        raw = raw.strip("\"'")
        if raw.lower() in {"true", "false"}:
            value = raw.lower() == "true"
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
        values[key] = value
    return values


def generate(
    seeds_path: Path,
    output_root: Path,
    variants: int,
    config_path: Path,
    near_dup_threshold: float = 0.88,
) -> Path:
    start_time = time.perf_counter()
    raw_seeds = read_jsonl(seeds_path)
    seeds = [ScenarioSeed.model_validate(row) for row in raw_seeds]
    if not seeds:
        raise ValueError("No scenario seeds found")

    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    config = read_flat_config(config_path)
    provider_name = config.get("provider", "offline")
    if not 0.0 <= near_dup_threshold <= 1.0:
        raise ValueError("near_dup_threshold must be between 0 and 1")

    if provider_name == "offline":
        provider = OfflineProvider(config.get("model_alias", "deterministic-demo-v1"))
    elif provider_name in {"openai", "nemotron"}:
        provider = OpenAICompatibleProvider(
            model_alias=config.get("model_alias", "gpt-3.5-turbo"),
            base_url=config.get("base_url"),
            max_retries=int(config.get("retries", 3)),
            temperature=float(config.get("temperature", 0.2)),
            max_tokens=int(config.get("max_tokens", 1800)),
        )
    else:
        raise ValueError(f"Provider '{provider_name}' is not supported; use 'offline' or 'openai'")

    concurrency = int(config.get("concurrency", 4))
    generated = generate_batch_concurrent(provider, seeds, variants, run_id, max_workers=concurrency)
    seed_by_id = {seed.seed_id: seed for seed in seeds}

    accepted, rejected = [], []
    rejection_categories: dict[str, int] = {}

    for trajectory in generated:
        val_result = validate(seed_by_id[trajectory.seed_id], trajectory)
        trajectory.validation = val_result
        trajectory.quality = score(seed_by_id[trajectory.seed_id], trajectory, val_result)

        if val_result["valid"] and trajectory.quality.overall >= 0.70:
            accepted.append(trajectory)
        else:
            reasons = val_result["errors"] or ["quality_score_below_threshold"]
            rejected.append({"trajectory_id": trajectory.trajectory_id, "reasons": reasons})
            for r in reasons:
                cat = r.split(":")[0] if ":" in r else r
                rejection_categories[cat] = rejection_categories.get(cat, 0) + 1

    unique, dedup_stats = deduplicate_pipeline(accepted, near_dup_threshold=near_dup_threshold)
    content = [item.model_dump(mode="json") for item in unique]
    digest = hashlib.sha256("\n".join(json.dumps(row, sort_keys=True) for row in content).encode()).hexdigest()

    version_dir = output_root / "v1" / run_id
    data_path = version_dir / "trajectories.jsonl"
    write_jsonl(data_path, content)

    duration = round(time.perf_counter() - start_time, 4)
    throughput = round(len(generated) / duration, 2) if duration > 0 else 0.0

    # Aggregate quality metrics
    if unique:
        mean_quality = round(sum(t.quality.overall for t in unique if t.quality) / len(unique), 3)
        mean_tool_valid = round(sum(t.quality.tool_valid for t in unique if t.quality) / len(unique), 3)
        mean_completion = round(sum(t.quality.completion for t in unique if t.quality) / len(unique), 3)
        mean_clarity = round(sum(t.quality.clarity for t in unique if t.quality) / len(unique), 3)
        mean_privacy = round(sum(t.quality.privacy_safety for t in unique if t.quality) / len(unique), 3)
        total_tokens = sum(t.metadata.get("estimated_tokens", 0) for t in generated)
        recovery_records = [t for t in unique if t.metadata.get("has_failure")]
        mean_recovery = round(sum(t.quality.recovery_score for t in recovery_records if t.quality) / len(recovery_records), 3) if recovery_records else None
    else:
        mean_quality = mean_tool_valid = mean_completion = mean_clarity = mean_recovery = mean_privacy = 0.0
        total_tokens = 0
        recovery_records = []

    categories = {item.metadata.get("category", "unknown") for item in unique}
    personas = {item.metadata.get("persona", "unknown") for item in unique}
    tool_sequences = {
        tuple(event.tool_call.tool_name for event in item.events if event.tool_call)
        for item in unique
    }
    request_tokens = [token for item in unique for token in re.findall(r"[a-z0-9]+", item.request.lower())]
    token_diversity = len(set(request_tokens)) / len(request_tokens) if request_tokens else 0.0

    manifest = {
        "dataset_version": "v1",
        "run_id": run_id,
        "provider": provider.alias,
        "seed_file": str(seeds_path),
        "seed_count": len(seeds),
        "variants_per_seed": variants,
        "generation_config": {
            "provider": provider_name,
            "model_alias": config.get("model_alias", provider.alias),
            "temperature": config.get("temperature", 0.0),
            "max_tokens": config.get("max_tokens", 1200),
            "concurrency": config.get("concurrency", 1),
            "retries": config.get("retries", 0),
            "seed": config.get("seed", 0),
            "near_dup_threshold": near_dup_threshold,
        },
        "timing_and_throughput": {
            "duration_seconds": duration,
            "trajectories_per_second": throughput,
            "total_estimated_tokens": total_tokens,
            "estimated_cost_usd": (
                0.00
                if provider_name == "offline"
                else (provider.estimate_cost_usd() if hasattr(provider, "estimate_cost_usd") else None)
            ),
            "api_metrics": provider.metrics() if hasattr(provider, "metrics") else None,
        },
        "counts": {
            "generated_count": len(generated),
            "accepted_before_dedup": len(accepted),
            "rejected_count": len(rejected),
            "exact_duplicates_removed": dedup_stats["exact_duplicates_removed"],
            "near_duplicates_removed": dedup_stats["near_duplicates_removed"],
            "total_duplicates_removed": dedup_stats["total_duplicates_removed"],
            "final_count": len(unique),
            "acceptance_rate": round(len(unique) / len(generated), 4) if generated else 0,
        },
        "quality_distribution": {
            "mean_overall": mean_quality,
            "mean_tool_valid": mean_tool_valid,
            "mean_completion": mean_completion,
            "mean_clarity": mean_clarity,
            "mean_recovery": mean_recovery,
            "mean_privacy_safety": mean_privacy,
        },
        "diversity": {
            "category_count": len(categories),
            "persona_count": len(personas),
            "unique_tool_sequence_count": len(tool_sequences),
            "request_token_type_token_ratio": round(token_diversity, 4),
        },
        "recovery_evaluation": {
            "recovery_scenario_count": len(recovery_records),
            "mean_recovery_score_on_recovery_scenarios": mean_recovery,
        },
        "sha256": digest,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "libraries": {
                pkg: (
                    __import__("importlib.metadata", fromlist=["version"]).version(pkg)
                    if __import__("importlib.util", fromlist=["find_spec"]).find_spec(pkg)
                    else "not_installed"
                )
                for pkg in ["pydantic", "pytest", "numpy", "pandas", "PyYAML"]
            },
        },
        "python": platform.python_version(),
        "rejection_summary": rejection_categories,
        "rejections": rejected,
    }

    (version_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset": str(data_path),
        "manifest": str(version_dir / "manifest.json"),
        "generated": len(generated),
        "accepted": len(unique),
        "rejected": len(rejected),
        "exact_duplicates_removed": dedup_stats["exact_duplicates_removed"],
        "near_duplicates_removed": dedup_stats["near_duplicates_removed"],
        "acceptance_rate": manifest["counts"]["acceptance_rate"],
        "duration_seconds": duration,
        "trajectories_per_second": throughput,
        "mean_quality": mean_quality,
    }, indent=2))
    return data_path


def _load_training_examples(seeds_path: Path, variants: int, near_dup_threshold: float):
    seeds = [ScenarioSeed.model_validate(row) for row in read_jsonl(seeds_path)]
    return build_condition_examples(seeds, variants=variants, near_dup_threshold=near_dup_threshold)


def run_evaluation(
    benchmark_path: Path,
    output_path: Path,
    condition: str = "smoke_rule_baseline",
    seeds_path: Path = Path("seeds/seeds.jsonl"),
    variants: int = 3,
    near_dup_threshold: float = 0.88,
) -> None:
    tasks = [BenchmarkTask.model_validate(row) for row in read_jsonl(benchmark_path)]
    if not tasks:
        raise ValueError("Benchmark is empty")
    training = _load_training_examples(seeds_path, variants, near_dup_threshold) if condition in {
        "manual-data", "synthetic-unfiltered", "synthetic-filtered"
    } else None
    result = evaluate(tasks, condition=condition, condition_examples=training)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


def run_comparison(
    benchmark_path: Path,
    output_path: Path,
    seeds_path: Path = Path("seeds/seeds.jsonl"),
    variants: int = 3,
    near_dup_threshold: float = 0.88,
) -> None:
    tasks = [BenchmarkTask.model_validate(row) for row in read_jsonl(benchmark_path)]
    if not tasks:
        raise ValueError("Benchmark is empty")
    training = _load_training_examples(seeds_path, variants, near_dup_threshold)
    comparison = compare_conditions(tasks, training)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps({
        "benchmark_tasks": comparison["benchmark_tasks"],
        "summary": comparison["summary"],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="synthetic-banking-support")
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser("generate", help="Generate and package deterministic offline trajectories")
    gen.add_argument("--seeds", type=Path, default=Path("seeds/seeds.jsonl"))
    gen.add_argument("--output", type=Path, default=Path("data/generated"))
    gen.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    gen.add_argument("--variants", type=int, default=12)
    gen.add_argument("--near-dup-threshold", type=float, default=0.88)

    ev = commands.add_parser("evaluate", help="Score agent condition on held-out tasks")
    ev.add_argument("--benchmark", type=Path, default=Path("data/evaluation/heldout.jsonl"))
    ev.add_argument("--output", type=Path, default=Path("reports/benchmark.json"))
    ev.add_argument("--seeds", type=Path, default=Path("seeds/seeds.jsonl"))
    ev.add_argument("--variants", type=int, default=3)
    ev.add_argument("--near-dup-threshold", type=float, default=0.88)
    ev.add_argument(
        "--condition",
        type=str,
        default="smoke_rule_baseline",
        choices=["smoke_rule_baseline", "base", "manual-data", "synthetic-unfiltered", "synthetic-filtered"],
    )

    comp = commands.add_parser("compare", help="Compare base, manual-data, synthetic-unfiltered, and synthetic-filtered conditions")
    comp.add_argument("--benchmark", type=Path, default=Path("data/evaluation/heldout.jsonl"))
    comp.add_argument("--output", type=Path, default=Path("reports/baselines_comparison.json"))
    comp.add_argument("--seeds", type=Path, default=Path("seeds/seeds.jsonl"))
    comp.add_argument("--variants", type=int, default=3)
    comp.add_argument("--near-dup-threshold", type=float, default=0.88)

    args = parser.parse_args()
    try:
        if args.command == "generate":
            if args.variants < 1:
                parser.error("--variants must be at least 1")
            generate(args.seeds, args.output, args.variants, args.config, near_dup_threshold=args.near_dup_threshold)
        elif args.command == "evaluate":
            run_evaluation(args.benchmark, args.output, condition=args.condition,
                           seeds_path=args.seeds, variants=args.variants,
                           near_dup_threshold=args.near_dup_threshold)
        elif args.command == "compare":
            run_comparison(args.benchmark, args.output, seeds_path=args.seeds,
                           variants=args.variants, near_dup_threshold=args.near_dup_threshold)
    except (ValidationError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
