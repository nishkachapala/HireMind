"""Day 3 - Phase 4: End-to-End verification across all 12 required scenarios."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from src.config import (
    CANDIDATES_FILE,
    EVAL_CASES_FILE,
    FIT_TRAIN_FILE,
    INTERVIEW_FEEDBACK_FILE,
    JOB_ROLES_FILE,
    OUTPUTS_DIR,
)
from src.graph.workflow import run_hiremind_case
from src.models.train_ffn import FFN_MODEL_PATH
from src.models.train_lr import INTERVIEW_OOF_FILE, LR_MODEL_PATH
from src.storage.db import DB_FILE, fetch_hiring_results, fetch_reasoning_logs
from src.storage.logger import LOG_FILE


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summarize_run(name: str, state: Dict[str, Any]) -> Dict[str, Any]:
    iv = state.get("interview_eval") or {}
    audit = state.get("stability_audit") or {}
    flags = state.get("routing_flags") or {}
    return {
        "scenario": name,
        "candidate_id": state.get("candidate_id"),
        "job_id": state.get("job_id"),
        "route_taken": flags.get("route_taken"),
        "fit_level": state.get("fit_level"),
        "fit_probability": state.get("fit_probability"),
        "interview_simulated": iv.get("simulated") if iv else None,
        "interview_questions_count": len(iv.get("questions") or []),
        "extra_questions_asked": iv.get("extra_questions_asked"),
        "decision_probs": state.get("decision_probs"),
        "stability_score": audit.get("stability_score"),
        "fragile_human_review": audit.get("fragile_human_review"),
        "judge_verdict": state.get("judge_verdict"),
        "retry_count": state.get("retry_count"),
        "decision_check_attempts": state.get("decision_check_attempts"),
        "decision": state.get("decision"),
        "needs_human_review": state.get("needs_human_review"),
        "errors": state.get("errors"),
        "step_outputs": state.get("step_outputs"),
    }


def main() -> None:
    protected_files = [
        CANDIDATES_FILE,
        JOB_ROLES_FILE,
        FIT_TRAIN_FILE,
        INTERVIEW_FEEDBACK_FILE,
        EVAL_CASES_FILE,
        INTERVIEW_OOF_FILE,
        LR_MODEL_PATH,
        FFN_MODEL_PATH,
    ]
    hashes_before = {p.name: _sha256(p) for p in protected_files}

    # Append-only verification: preserve any existing SQLite & log history across restarts
    initial_results = fetch_hiring_results()
    initial_logs = fetch_reasoning_logs()
    initial_c145_results = fetch_hiring_results("C145")
    initial_total_count = len(initial_results)
    initial_c145_count = len(initial_c145_results)

    fragile_custom_candidate = {
        "candidate_id": "C_FRAGILE",
        "resume_text": (
            "Candidate with 2 years of software engineering work using Python, FastAPI, SQL, and Docker. "
            "Built a scalable microservice backend for internal order management and reporting tasks."
        ),
        "skills": ["Python", "FastAPI", "SQL", "Docker"],
        "experience_years": 2,
        "projects": ["scalable microservice backend"],
    }

    scenarios: List[Dict[str, Any]] = []

    # 1. Normal candidate
    s1 = run_hiremind_case("C145", "J001")
    assert s1["decision"] == "Hire"
    assert s1["judge_verdict"] == "pass"
    assert s1["interview_eval"]["simulated"] is True
    assert s1["needs_human_review"] is False
    scenarios.append(_summarize_run("1_normal_candidate", s1))

    # 2. Borderline candidate (must ask >= 2 extra questions)
    s2 = run_hiremind_case("C147", "J002")
    assert s2["routing_flags"]["is_borderline"] is True
    assert s2["interview_eval"]["extra_questions_asked"] is True
    assert len(s2["interview_eval"]["questions"]) >= 5
    assert s2["interview_eval"]["simulated"] is True
    assert s2["judge_verdict"] == "pass"
    scenarios.append(_summarize_run("2_borderline_candidate", s2))

    # 3. Missing experience (null -> skip scoring & interview, fit_level empty, Judge pass -> Hold)
    s3 = run_hiremind_case("C158", "J001")
    assert s3["routing_flags"]["missing_info"] is True
    assert s3["fit_level"] == ""
    assert s3["interview_eval"] == {}
    assert s3["judge_verdict"] == "pass"
    assert s3["decision"] == "Hold"
    scenarios.append(_summarize_run("3_missing_experience", s3))

    # 4. Empty skills ([] -> skip scoring & interview, fit_level empty, Judge pass -> Hold)
    s4 = run_hiremind_case("C159", "J002")
    assert s4["routing_flags"]["missing_info"] is True
    assert s4["fit_level"] == ""
    assert s4["interview_eval"] == {}
    assert s4["judge_verdict"] == "pass"
    assert s4["decision"] == "Hold"
    scenarios.append(_summarize_run("4_empty_skills", s4))

    # 5. Empty resume ("" -> skip scoring & interview, fit_level empty, Judge pass -> Hold)
    s5 = run_hiremind_case("C160", "J003")
    assert s5["routing_flags"]["missing_info"] is True
    assert s5["fit_level"] == ""
    assert s5["interview_eval"] == {}
    assert s5["judge_verdict"] == "pass"
    assert s5["decision"] == "Hold"
    scenarios.append(_summarize_run("5_empty_resume", s5))

    # 6. Zero experience (0 -> valid, runs full scoring, LR, interview, FFN, stability, Judge, Decision)
    s6 = run_hiremind_case("C157", "J004")
    assert s6["routing_flags"]["missing_info"] is False
    assert s6["fit_level"] != ""
    assert s6["interview_eval"]["simulated"] is True
    assert s6["judge_verdict"] == "pass"
    assert s6["decision"] in {"Hire", "Hold", "Reject"}
    scenarios.append(_summarize_run("6_zero_experience", s6))

    # 7. Unknown candidate ID (error reported, no decision)
    s7 = run_hiremind_case("C999", "J001")
    assert s7["routing_flags"]["unknown_id"] is True
    assert s7["decision"] == ""
    assert len(s7["errors"]) >= 1
    scenarios.append(_summarize_run("7_unknown_candidate_id", s7))

    # 8. Unknown job ID (error reported, no decision)
    s8 = run_hiremind_case("C145", "J999")
    assert s8["routing_flags"]["unknown_id"] is True
    assert s8["decision"] == ""
    assert len(s8["errors"]) >= 1
    scenarios.append(_summarize_run("8_unknown_job_id", s8))

    # 9. Deliberate Judge failure followed by successful retry
    s9 = run_hiremind_case("C145", "J001", test_fault_injection="judge_fail_once")
    assert s9["retry_count"] == 1
    assert s9["judge_verdict"] == "pass"
    assert s9["decision"] == "Hire"
    assert s9["needs_human_review"] is False
    scenarios.append(_summarize_run("9_judge_fail_then_retry_pass", s9))

    # 10. Judge failure after maximum retries (retry_count == 2 -> needs_human_review=True, Decision skipped)
    s10 = run_hiremind_case("C145", "J001", test_fault_injection="judge_fail_always")
    assert s10["retry_count"] == 2
    assert s10["judge_verdict"] == "fail"
    assert s10["needs_human_review"] is True
    assert s10["decision"] == ""
    scenarios.append(_summarize_run("10_judge_fail_max_retries", s10))

    # 11. Stability Auditor fragile case (stability_score < 0.55 -> fragile + human review, FFN preserved)
    s11 = run_hiremind_case("C_FRAGILE", "J002", custom_candidate=fragile_custom_candidate)
    ffn_top = max(s11["decision_probs"], key=s11["decision_probs"].get)
    assert s11["stability_audit"]["stability_score"] < 0.55
    assert s11["stability_audit"]["fragile_human_review"] is True
    assert s11["decision"] == ffn_top  # FFN prediction preserved unchanged
    assert s11["needs_human_review"] is True
    scenarios.append(_summarize_run("11_stability_auditor_fragile", s11))

    # 12. Decision code-check failure (fails twice -> needs_human_review=True)
    s12 = run_hiremind_case("C145", "J001", test_fault_injection="decision_code_fail_twice")
    assert s12["judge_verdict"] == "pass"
    assert s12["decision_check_attempts"] == 2
    assert s12["needs_human_review"] is True
    assert s12["decision"] == ""
    scenarios.append(_summarize_run("12_decision_code_check_failure", s12))

    # Verify SQLite append-only history & log safety
    all_results = fetch_hiring_results()
    all_logs = fetch_reasoning_logs()
    c145_results = fetch_hiring_results("C145")
    log_text = LOG_FILE.read_text(encoding="utf-8")

    assert len(all_results) == initial_total_count + 12, (
        f"Expected +12 hiring_results rows (total {initial_total_count + 12}), got {len(all_results)}"
    )
    assert len(c145_results) == initial_c145_count + 5, (
        f"Expected +5 append-only C145 runs (total {initial_c145_count + 5}), got {len(c145_results)}"
    )
    assert len(all_logs) > len(initial_logs), "reasoning_logs did not grow after test run"
    assert "sk-or-" not in log_text and "OPENROUTER_API_KEY=" not in log_text

    hashes_after = {p.name: _sha256(p) for p in protected_files}
    assert hashes_before == hashes_after, "Protected Day 1/Day 2 files were altered!"

    report = {
        "all_12_scenarios_passed": True,
        "sqlite_verification": {
            "hiring_results_total_rows": len(all_results),
            "hiring_results_added_this_run": len(all_results) - initial_total_count,
            "c145_append_only_rows": len(c145_results),
            "reasoning_logs_total_rows": len(all_logs),
            "hiring_results_rows": all_results[-12:],
        },
        "log_verification": {
            "log_file": str(LOG_FILE),
            "total_log_lines": len(log_text.splitlines()),
            "sample_log_lines": log_text.splitlines()[:12],
        },
        "integrity_check": "All Day 1 datasets and Day 2 model artifacts unchanged (SHA-256 verified).",
        "scenarios": scenarios,
    }
    (OUTPUTS_DIR / "day3_test_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
