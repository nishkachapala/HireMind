"""Day 3 - Phase 3: LangGraph StateGraph wiring all 12 nodes & conditional routes."""

from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    decision_model_node,
    decision_node,
    final_synthesizer_node,
    fit_prediction_node,
    interview_simulation_node,
    judge_node,
    planner_node,
    reasoning_node,
    replanner_node,
    retrieval_node,
    skill_analysis_node,
    stability_auditor_node,
)
from src.graph.state import HireMindState


def _route_after_retrieval(state: HireMindState) -> str:
    flags = state.get("routing_flags") or {}
    if flags.get("unknown_id"):
        return "final_synthesizer"
    if flags.get("missing_info"):
        return "reasoning"
    return "skill_analysis"


def _route_after_judge(state: HireMindState) -> str:
    verdict = state.get("judge_verdict")
    retry_count = int(state.get("retry_count") or 0)
    if verdict == "pass":
        return "decision"
    if retry_count < 2:
        return "replanner"
    return "final_synthesizer"


def _route_after_replanner(state: HireMindState) -> str:
    failed_step = state.get("failed_step") or "reasoning"
    if (state.get("routing_flags") or {}).get("missing_info"):
        return "reasoning"
    valid_targets = {
        "skill_analysis",
        "fit_prediction",
        "interview_simulation",
        "decision_model",
        "stability_auditor",
        "reasoning",
    }
    return failed_step if failed_step in valid_targets else "reasoning"


def _route_after_decision(state: HireMindState) -> str:
    attempts = int(state.get("decision_check_attempts") or 0)
    if state.get("needs_human_review") and attempts >= 2 and not state.get("decision"):
        return "final_synthesizer"
    if not state.get("decision") and attempts < 2:
        return "decision"
    # If proposed decision failed check on attempt 1 (decision_reason mentions failed), rerun once
    if "Decision code check failed" in str(state.get("decision_reason") or "") and attempts < 2:
        return "decision"
    return "final_synthesizer"


def build_hiremind_graph(include_part_g: bool = True):
    """Compile the 12-node HireMind LangGraph StateGraph with conditional routing."""
    graph = StateGraph(HireMindState)

    graph.add_node("planner", planner_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("skill_analysis", skill_analysis_node)
    graph.add_node("fit_prediction", fit_prediction_node)
    graph.add_node("interview_simulation", interview_simulation_node)
    graph.add_node("decision_model", decision_model_node)
    if include_part_g:
        graph.add_node("stability_auditor", stability_auditor_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("judge", judge_node)
    graph.add_node("replanner", replanner_node)
    graph.add_node("decision", decision_node)
    graph.add_node("final_synthesizer", final_synthesizer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retrieval")

    graph.add_conditional_edges(
        "retrieval",
        _route_after_retrieval,
        {
            "final_synthesizer": "final_synthesizer",
            "reasoning": "reasoning",
            "skill_analysis": "skill_analysis",
        },
    )

    graph.add_edge("skill_analysis", "fit_prediction")
    graph.add_edge("fit_prediction", "interview_simulation")
    graph.add_edge("interview_simulation", "decision_model")
    if include_part_g:
        graph.add_edge("decision_model", "stability_auditor")
        graph.add_edge("stability_auditor", "reasoning")
    else:
        graph.add_edge("decision_model", "reasoning")
    graph.add_edge("reasoning", "judge")

    graph.add_conditional_edges(
        "judge",
        _route_after_judge,
        {
            "decision": "decision",
            "replanner": "replanner",
            "final_synthesizer": "final_synthesizer",
        },
    )

    replanner_targets = {
        "skill_analysis": "skill_analysis",
        "fit_prediction": "fit_prediction",
        "interview_simulation": "interview_simulation",
        "decision_model": "decision_model",
        "reasoning": "reasoning",
    }
    if include_part_g:
        replanner_targets["stability_auditor"] = "stability_auditor"

    graph.add_conditional_edges(
        "replanner",
        _route_after_replanner,
        replanner_targets,
    )

    graph.add_conditional_edges(
        "decision",
        _route_after_decision,
        {
            "decision": "decision",
            "final_synthesizer": "final_synthesizer",
        },
    )

    graph.add_edge("final_synthesizer", END)
    return graph.compile()


_COMPILED_GRAPH = None
_COMPILED_ABLATION_GRAPH = None


def run_hiremind_case(
    candidate_id: str,
    job_id: str,
    custom_candidate: Optional[Dict[str, Any]] = None,
    test_fault_injection: str = "",
    include_part_g: bool = True,
) -> HireMindState:
    """Invoke the compiled HireMind graph on one candidate-role pair."""
    global _COMPILED_GRAPH, _COMPILED_ABLATION_GRAPH
    if include_part_g:
        if _COMPILED_GRAPH is None:
            _COMPILED_GRAPH = build_hiremind_graph(include_part_g=True)
        graph_app = _COMPILED_GRAPH
    else:
        if _COMPILED_ABLATION_GRAPH is None:
            _COMPILED_ABLATION_GRAPH = build_hiremind_graph(include_part_g=False)
        graph_app = _COMPILED_ABLATION_GRAPH

    initial_state: HireMindState = {
        "plan": [],
        "current_step": 0,
        "retrieved_context": [],
        "reasoning": "",
        "judge_verdict": "",
        "judge_feedback": "",
        "failed_step": "",
        "retry_count": 0,
        "needs_human_review": False,
        "step_outputs": [],
        "errors": [],
        "candidate_id": candidate_id,
        "job_id": job_id,
        "skill_features": {},
        "fit_level": "",
        "interview_eval": {},
        "decision_probs": {},
        "decision": "",
        "class_probabilities": {},
        "fit_probability": 0.0,
        "stability_audit": {},
        "routing_flags": {},
        "replan_guidance": {},
        "decision_check_attempts": 0,
        "decision_reason": "",
        "final_report": {"_custom_candidate": custom_candidate} if custom_candidate else {},
        "run_id": "",
        "test_fault_injection": test_fault_injection,
    }
    return graph_app.invoke(initial_state, config={"recursion_limit": 40})
