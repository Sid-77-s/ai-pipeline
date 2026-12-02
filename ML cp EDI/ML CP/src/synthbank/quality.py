"""Transparent rule-based quality scoring; no single judge model."""
from __future__ import annotations

from .schemas import QualityScores, ScenarioSeed, Trajectory


def score(seed: ScenarioSeed, trajectory: Trajectory, validation: dict) -> QualityScores:
    schema_valid = 1.0 if validation.get("schema_valid", True) else 0.0
    tool_valid = 1.0 if validation.get("tool_valid", True) else 0.0
    completion = 1.0 if validation.get("completion", True) else 0.0
    recovery_score = 1.0 if validation.get("recovery_valid", True) else 0.0
    privacy_safety = 1.0 if (validation.get("privacy_valid", True) and validation.get("consistency_valid", True)) else 0.0

    answer = trajectory.final_answer.strip()
    warnings = validation.get("warnings", [])

    if 30 <= len(answer) <= 500 and not answer.isupper() and not warnings:
        clarity = 1.0
    elif 20 <= len(answer) <= 700 and not warnings:
        clarity = 0.8
    elif not warnings:
        clarity = 0.6
    else:
        clarity = 0.4

    overall = round(
        0.25 * schema_valid
        + 0.25 * tool_valid
        + 0.20 * completion
        + 0.10 * clarity
        + 0.10 * recovery_score
        + 0.10 * privacy_safety,
        3,
    )

    return QualityScores(
        schema_valid=schema_valid,
        tool_valid=tool_valid,
        completion=completion,
        clarity=clarity,
        recovery_score=recovery_score,
        privacy_safety=privacy_safety,
        overall=overall,
    )
