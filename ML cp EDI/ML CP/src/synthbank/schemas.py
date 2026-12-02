"""Typed contracts for scenario seeds and tool-use trajectories."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScenarioSeed(StrictModel):
    seed_id: str
    objective: str
    context: dict[str, str]
    persona: str
    available_tools: list[str]
    tool_constraints: list[str]
    success_criteria: list[str]
    failure_modes: list[str]
    difficulty: int = Field(ge=1, le=5)
    required_steps: list[str]
    distractors: list[str] = Field(default_factory=list)
    output_schema: str
    category: str = "general"
    expected_failure: str | None = None
    recovery_steps: list[str] = Field(default_factory=list)
    wording_variants: list[str] = Field(default_factory=list)
    counterfactual_condition: str | None = None


class ToolCall(StrictModel):
    tool_name: str
    arguments: dict[str, Any]


class TrajectoryEvent(StrictModel):
    event_type: Literal["plan", "tool_call", "tool_result", "failure", "recovery", "final"]
    content: str
    tool_call: ToolCall | None = None
    tool_name: str | None = None
    result: dict[str, Any] | None = None


class QualityScores(StrictModel):
    schema_valid: float = Field(ge=0, le=1)
    tool_valid: float = Field(ge=0, le=1)
    completion: float = Field(ge=0, le=1)
    clarity: float = Field(ge=0, le=1)
    recovery_score: float = Field(default=1.0, ge=0, le=1)
    privacy_safety: float = Field(default=1.0, ge=0, le=1)
    overall: float = Field(ge=0, le=1)


class Trajectory(StrictModel):
    trajectory_id: str
    seed_id: str
    request: str
    events: list[TrajectoryEvent]
    final_answer: str
    metadata: dict[str, Any]
    validation: dict[str, Any] = Field(default_factory=dict)
    quality: QualityScores | None = None


class BenchmarkTask(StrictModel):
    task_id: str
    prompt: str
    expected_tool_sequence: list[str]
    expected_outcome: str
    difficulty: int = Field(ge=1, le=5)
    category: str
    requires_recovery: bool = False
