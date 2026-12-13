"""Separate opt-in live OpenRouter integration suite for HireMind Step 10 verification.

This module NEVER consumes paid OpenRouter credits automatically. Live execution
requires both OPENROUTER_API_KEY and explicit --confirm-paid-calls invocation.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import src.storage.db as db_mod
import src.storage.logger as logger_mod
from src.config import OUTPUTS_DIR
from src.graph.llm import (
    DEFAULT_OPENROUTER_MODEL,
    get_llm_usage_snapshot,
    get_openrouter_api_key,
    reset_llm_usage_tracker,
)
from src.graph.workflow import run_hiremind_case

FRAGILE_CUSTOM_CANDIDATE = {
    "candidate_id": "C_FRAGILE",
    "resume_text": (
        "Candidate with 2 years of software engineering work using Python, FastAPI, SQL, and Docker. "
        "Built a scalable microservice backend for internal order management and reporting tasks."
    ),
    "skills": ["Python", "FastAPI", "SQL", "Docker"],
    "experience_years": 2,
    "projects": ["scalable microservice backend"],
}


@contextlib.contextmanager
def _isolated_live_storage(target_dir: Path) -> Iterator[None]:
    target_dir.mkdir(parents=True, exist_ok=True)
    orig_db = db_mod.DB_FILE
    orig_log = logger_mod.LOG_FILE
    db_mod.DB_FILE = target_dir / "live_suite_hiremind.db"
    logger_mod.LOG_FILE = target_dir / "live_suite_hiremind.log"
    try:
        yield
    finally:
        db_mod.DB_FILE = orig_db
        logger_mod.LOG_FILE = orig_log


def classify_scenario9_recovery(state: Dict[str, Any]) -> Dict[str, Any]:
    """Classify Scenario 9 outcome without equating safe escalation to recovery."""
    retry_count = int(state.get("retry_count") or 0)
    verdict = str(state.get("judge_verdict") or "")
    decision = str(state.get("decision") or "")
    needs_review = bool(state.get("needs_human_review"))

    if retry_count == 1 and verdict == "pass" and decision == "Hire" and not needs_review:
        status = "recovered_in_one_retry"
    elif retry_count == 2 and verdict == "pass" and decision == "Hire":
        status = "recovered_after_two_retries"
    elif verdict == "fail" and needs_review and decision == "":
        status = "escalated_after_max_retries"
    else:
        status = "unexpected_outcome"

    return {
        "recovery_status": status,
        "exact_one_retry_compliant": status == "recovered_in_one_retry",
        "prediction_recovered": status in {"recovered_in_one_retry", "recovered_after_two_retries"},
        "safe_escalation_triggered": verdict == "fail" and needs_review and decision == "",
        "retry_count": retry_count,
        "judge_verdict": verdict,
        "decision": decision,
        "needs_human_review": needs_review,
    }


def evaluate_live_scenario_result(name: str, state: Dict[str, Any], latency_ms: float) -> Dict[str, Any]:
    """Evaluate one live run's invariant, consistency, escalation, and API metadata."""
    report = state.get("final_report") or {}
    llm_exec = report.get("llm_execution") or {}
    iv = state.get("interview_eval") or {}
    audit = state.get("stability_audit") or {}
    probs = state.get("decision_probs") or {}
    flags = state.get("routing_flags") or {}
    checks: Dict[str, bool] = {}

    if name == "1_normal_candidate":
        checks = {
            "decision_is_hire": state.get("decision") == "Hire",
            "judge_passed": state.get("judge_verdict") == "pass",
            "simulated_flag": iv.get("simulated") is True,
            "not_flagged_for_review": state.get("needs_human_review") is False,
        }
    elif name == "2_borderline_candidate":
        checks = {
            "borderline_routed": bool(flags.get("is_borderline")),
            "extra_questions_flag": iv.get("extra_questions_asked") is True,
            "at_least_5_questions": len(iv.get("questions") or []) >= 5,
            "simulated_flag": iv.get("simulated") is True,
            "judge_passed": state.get("judge_verdict") == "pass",
        }
    elif name in {"3_missing_experience", "4_empty_skills", "5_empty_resume"}:
        checks = {
            "missing_info_routed": bool(flags.get("missing_info")),
            "fit_level_empty": state.get("fit_level") == "",
            "interview_skipped": iv == {},
            "judge_passed": state.get("judge_verdict") == "pass",
            "decision_is_hold": state.get("decision") == "Hold",
        }
    elif name == "6_zero_experience":
        checks = {
            "zero_exp_not_missing": flags.get("missing_info") is False,
            "fit_level_present": bool(state.get("fit_level")),
            "simulated_flag": iv.get("simulated") is True,
            "judge_passed": state.get("judge_verdict") == "pass",
            "valid_decision": state.get("decision") in {"Hire", "Hold", "Reject"},
        }
    elif name in {"7_unknown_candidate_id", "8_unknown_job_id"}:
        checks = {
            "unknown_routed": bool(flags.get("unknown_id")),
            "decision_empty": state.get("decision") == "",
            "error_recorded": len(state.get("errors") or []) >= 1,
        }
    elif name == "9_judge_fail_then_retry_pass":
        s9_info = classify_scenario9_recovery(state)
        checks = {
            "exact_one_retry_compliant": s9_info["exact_one_retry_compliant"],
            "judge_passed": state.get("judge_verdict") == "pass",
            "decision_is_hire": state.get("decision") == "Hire",
            "not_flagged_for_review": state.get("needs_human_review") is False,
        }
    elif name == "10_judge_fail_max_retries":
        checks = {
            "max_retries_2": state.get("retry_count") == 2,
            "judge_failed": state.get("judge_verdict") == "fail",
            "human_review_required": state.get("needs_human_review") is True,
            "decision_empty": state.get("decision") == "",
        }
    elif name == "11_stability_auditor_fragile":
        ffn_top = max(probs, key=probs.get) if probs else ""
        checks = {
            "stability_below_0_55": float(audit.get("stability_score", 1.0)) < 0.55,
            "fragile_flag_true": audit.get("fragile_human_review") is True,
            "ffn_preserved": state.get("decision") == ffn_top,
            "human_review_required": state.get("needs_human_review") is True,
            "judge_passed": state.get("judge_verdict") == "pass",
        }
    elif name == "12_decision_code_check_failure":
        checks = {
            "judge_passed": state.get("judge_verdict") == "pass",
            "two_check_attempts": state.get("decision_check_attempts") == 2,
            "human_review_required": state.get("needs_human_review") is True,
            "decision_empty": state.get("decision") == "",
        }

    return {
        "scenario": name,
        "candidate_id": state.get("candidate_id"),
        "job_id": state.get("job_id"),
        "passed": all(checks.values()) if checks else False,
        "checks": checks,
        "judge_verdict": state.get("judge_verdict"),
        "judge_feedback": state.get("judge_feedback"),
        "judge_structured_checks": flags.get("judge_structured_checks", {}),
        "retry_count": int(state.get("retry_count") or 0),
        "decision": state.get("decision"),
        "needs_human_review": bool(state.get("needs_human_review")),
        "employment_authorization_granted": report.get("employment_authorization_granted", False),
        "stability_score": audit.get("stability_score"),
        "llm_status": llm_exec.get("status"),
        "live_calls": int(llm_exec.get("live_calls") or 0),
        "fallback_calls": int(llm_exec.get("fallback_calls") or 0),
        "latency_ms": round(latency_ms, 2),
        **({"scenario9_recovery": classify_scenario9_recovery(state)} if name == "9_judge_fail_then_retry_pass" else {}),
    }


ALL_LIVE_CASES = [
    ("1_normal_candidate", "C145", "J001", None, ""),
    ("2_borderline_candidate", "C147", "J002", None, ""),
    ("3_missing_experience", "C158", "J001", None, ""),
    ("4_empty_skills", "C159", "J002", None, ""),
    ("5_empty_resume", "C160", "J003", None, ""),
    ("6_zero_experience", "C157", "J004", None, ""),
    ("7_unknown_candidate_id", "C999", "J001", None, ""),
    ("8_unknown_job_id", "C145", "J999", None, ""),
    ("9_judge_fail_then_retry_pass", "C145", "J001", None, "judge_fail_once"),
    ("10_judge_fail_max_retries", "C145", "J001", None, "judge_fail_always"),
    ("11_stability_auditor_fragile", "C_FRAGILE", "J002", FRAGILE_CUSTOM_CANDIDATE, ""),
    ("12_decision_code_check_failure", "C145", "J001", None, "decision_code_fail_twice"),
]


def resolve_selected_scenarios(scenarios: Optional[List[str]]) -> List[tuple]:
    """Resolve scenario numbers or names (e.g. ['6', '11']) in canonical suite order."""
    if not scenarios:
        return list(ALL_LIVE_CASES)
    tokens: List[str] = []
    for raw in scenarios:
        for part in str(raw).split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens:
        return list(ALL_LIVE_CASES)

    selected_names = set()
    unknown: List[str] = []
    for tok in tokens:
        matches = [
            c[0]
            for c in ALL_LIVE_CASES
            if c[0].lower() == tok or c[0].split("_", 1)[0] == tok
        ]
        if not matches:
            unknown.append(tok)
        else:
            selected_names.update(matches)
    if unknown:
        valid = [c[0] for c in ALL_LIVE_CASES]
        raise ValueError(f"Unknown scenario selector(s): {unknown}. Valid scenarios: {valid}")
    return [c for c in ALL_LIVE_CASES if c[0] in selected_names]


def run_live_integration_suite(
    trials: int = 1,
    confirm_paid_calls: bool = False,
    output_path: Optional[Path] = None,
    scenarios: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute live OpenRouter suite (all 12 or filtered --scenarios) only when confirmed."""
    selected_cases = resolve_selected_scenarios(scenarios)
    selected_names = [c[0] for c in selected_cases]

    if not confirm_paid_calls:
        return {
            "status": "BLOCKED",
            "executed": False,
            "selected_scenarios": selected_names,
            "reason": "Pass confirm_paid_calls=True (--confirm-paid-calls) to authorize OpenRouter API usage.",
        }
    if not get_openrouter_api_key():
        return {
            "status": "BLOCKED",
            "executed": False,
            "selected_scenarios": selected_names,
            "reason": "OPENROUTER_API_KEY not found in environment or Google Colab Secrets.",
        }

    trial_reports: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        with _isolated_live_storage(Path(tmpdir)):
            for trial_idx in range(1, max(1, trials) + 1):
                reset_llm_usage_tracker()
                scenario_rows: List[Dict[str, Any]] = []
                for name, cid, jid, custom, fault in selected_cases:
                    t0 = time.perf_counter()
                    state = run_hiremind_case(
                        candidate_id=cid,
                        job_id=jid,
                        custom_candidate=custom,
                        test_fault_injection=fault,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    scenario_rows.append(evaluate_live_scenario_result(name, state, elapsed_ms))

                usage = get_llm_usage_snapshot()
                s9_row = next(
                    (r for r in scenario_rows if r["scenario"] == "9_judge_fail_then_retry_pass"),
                    None,
                )
                trial_reports.append(
                    {
                        "trial": trial_idx,
                        "passed_count": sum(1 for r in scenario_rows if r["passed"]),
                        "total_scenarios": len(scenario_rows),
                        "all_scenarios_passed": all(r["passed"] for r in scenario_rows),
                        "scenario9_exact_one_retry_compliant": (
                            s9_row["scenario9_recovery"]["exact_one_retry_compliant"]
                            if s9_row is not None
                            else None
                        ),
                        "scenario9_recovery_status": (
                            s9_row["scenario9_recovery"]["recovery_status"]
                            if s9_row is not None
                            else "not_run"
                        ),
                        "api_usage": usage,
                        "scenarios": scenario_rows,
                    }
                )

    ran_s9 = [t for t in trial_reports if t["scenario9_exact_one_retry_compliant"] is not None]
    s9_exact_count = sum(1 for t in ran_s9 if t["scenario9_exact_one_retry_compliant"])
    total_trials = len(trial_reports)
    if ran_s9:
        s9_summary = {
            "status": "EVALUATED",
            "compliant_trials": s9_exact_count,
            "total_trials": len(ran_s9),
            "compliance_rate": round(s9_exact_count / max(1, len(ran_s9)), 4),
            "note": "Reports exact retry_count==1 recovery strictly; safe escalation at retry_count==2 is never counted as recovery.",
        }
    else:
        s9_summary = {
            "status": "NOT_RUN",
            "compliant_trials": 0,
            "total_trials": 0,
            "compliance_rate": None,
            "note": "Scenario 9 was not included in the selected scenario subset.",
        }

    all_passed_trials = sum(1 for t in trial_reports if t["all_scenarios_passed"])
    summary = {
        "status": "COMPLETED",
        "executed": True,
        "model_id": DEFAULT_OPENROUTER_MODEL,
        "selected_scenarios": selected_names,
        "trials": total_trials,
        "trials_all_selected_passed": all_passed_trials,
        "trials_all_12_passed": all_passed_trials if len(selected_cases) == len(ALL_LIVE_CASES) else None,
        "scenario9_exact_one_retry_compliance": s9_summary,
        "total_live_calls": sum(t["api_usage"]["live_calls"] for t in trial_reports),
        "total_fallback_calls": sum(t["api_usage"]["fallback_calls"] for t in trial_reports),
        "total_tokens": sum(t["api_usage"]["total_tokens"] for t in trial_reports),
        "trial_reports": trial_reports,
    }

    default_name = (
        "live_integration_report.json"
        if len(selected_cases) == len(ALL_LIVE_CASES)
        else "live_targeted_report.json"
    )
    target_out = output_path or (OUTPUTS_DIR / default_name)
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Opt-in Live OpenRouter Integration Suite for HireMind")
    parser.add_argument("--trials", type=int, default=1, help="Number of live trials to execute")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario numbers or names (e.g. --scenarios 6 11) to conserve credits",
    )
    parser.add_argument(
        "--confirm-paid-calls",
        action="store_true",
        help="Explicitly authorize live OpenRouter API calls",
    )
    args = parser.parse_args()
    result = run_live_integration_suite(
        trials=args.trials,
        confirm_paid_calls=args.confirm_paid_calls,
        scenarios=args.scenarios,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
