"""Ablation experiments for filter thresholds, deduplication, and corpus scaling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dedup import deduplicate_pipeline, near_duplicate_filter
from .generation import OfflineProvider, generate_batch_concurrent
from .quality import score
from .schemas import ScenarioSeed, Trajectory
from .validation import validate


def run_filter_threshold_ablation(
    seeds: list[ScenarioSeed],
    variants: int = 6,
    thresholds: list[float] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Sweep quality thresholds to measure acceptance yield, rejections, and trade-offs."""
    if thresholds is None:
        thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

    provider = OfflineProvider()
    run_id = "ablation-run"
    candidates = generate_batch_concurrent(provider, seeds, variants, run_id, max_workers=4)
    seed_by_id = {s.seed_id: s for s in seeds}

    scored_trajectories: list[tuple[Trajectory, dict, float]] = []
    for traj in candidates:
        v_res = validate(seed_by_id[traj.seed_id], traj)
        q_score = score(seed_by_id[traj.seed_id], traj, v_res)
        traj.validation = v_res
        traj.quality = q_score
        scored_trajectories.append((traj, v_res, q_score.overall))

    results: list[dict[str, Any]] = []
    for thresh in thresholds:
        accepted = [t for t, v, q in scored_trajectories if v["valid"] and q >= thresh]
        rejections = len(candidates) - len(accepted)
        unique, dedup_stats = deduplicate_pipeline(accepted, near_dup_threshold=0.88)
        results.append({
            "quality_threshold": thresh,
            "total_candidates": len(candidates),
            "accepted_count": len(accepted),
            "rejections": rejections,
            "acceptance_rate": round(len(accepted) / len(candidates), 4),
            "post_dedup_count": len(unique),
            "duplicates_removed": dedup_stats["total_duplicates_removed"],
        })

    payload = {
        "experiment": "quality_threshold_ablation",
        "total_seeds": len(seeds),
        "variants_per_seed": variants,
        "total_generated": len(candidates),
        "results": results,
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def run_dedup_threshold_ablation(
    trajectories: list[Trajectory],
    thresholds: list[float] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Ablate near-duplicate sensitivity across Jaccard similarity thresholds."""
    if thresholds is None:
        thresholds = [0.70, 0.75, 0.80, 0.85, 0.88, 0.92, 0.95]

    results: list[dict[str, Any]] = []
    for thresh in thresholds:
        kept, removed = near_duplicate_filter(trajectories, threshold=thresh)
        results.append({
            "similarity_threshold": thresh,
            "input_count": len(trajectories),
            "kept_count": len(kept),
            "removed_duplicates": removed,
            "duplicate_ratio": round(removed / len(trajectories), 4) if trajectories else 0.0,
        })

    payload = {
        "experiment": "dedup_threshold_ablation",
        "thresholds_tested": len(thresholds),
        "results": results,
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
