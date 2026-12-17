from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class WorkerOutput(BaseModel):
    worker_name: str
    task_name: str
    summary: str
    used_llm: bool = False
    used_fallback: bool = False


class OrchestrationError(BaseModel):
    step: int
    worker_name: str
    error_type: str
    message: str


class LabRunState(BaseModel):
    run_id: str
    goal: str
    llm_mode: str = "offline_fallback"
    max_steps: int = 5
    steps_used: int = 0
    status: Literal["running", "completed", "budget_reached"] = "running"
    plan: list[str] = Field(default_factory=list)
    worker_outputs: list[WorkerOutput] = Field(default_factory=list)
    errors: list[OrchestrationError] = Field(default_factory=list)
    quality_notes: list[str] = Field(default_factory=list)
    final_deliverable: str = ""
    deliverable_filename: str = "deliverable.md"
