"""Day 3 - Phase 1: HireMindState extending BaseState (Part D & Section 2.11)."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class BaseState(TypedDict):
    """Universal capstone state shared across all six projects (Part D)."""

    plan: List[str]
    current_step: int
    retrieved_context: List[dict]
    reasoning: str
    judge_verdict: str
    judge_feedback: str
    failed_step: str
    retry_count: int
    needs_human_review: bool
    step_outputs: List[str]
    errors: List[str]


class HireMindState(BaseState):
    """Project 2 state extending BaseState with HireMind fields & control metadata."""

    # Section 2.11 required fields
    candidate_id: str
    job_id: str
    skill_features: Dict[str, Any]
    fit_level: str
    interview_eval: Dict[str, Any]
    decision_probs: Dict[str, float]
    decision: str

    # Auxiliary model, Part G stability, routing & audit fields
    class_probabilities: Dict[str, float]
    fit_probability: float
    stability_audit: Dict[str, Any]
    routing_flags: Dict[str, Any]
    replan_guidance: Dict[str, str]
    decision_check_attempts: int
    decision_reason: str
    final_report: Dict[str, Any]
    run_id: str
    test_fault_injection: str
