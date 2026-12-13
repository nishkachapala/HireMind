"""Day 4 - Phase 2: Full Evaluation Suite (16 eval_cases, 5 pairs, Part G ablation, Single-LLM)."""

from __future__ import annotations

import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.metrics import accuracy_score, f1_score

import src.storage.db as db_mod
import src.storage.logger as logger_mod
from src.config import (
    CANDIDATES_FILE,
    DECISION_CLASSES,
    EVAL_CASES_FILE,
    JOB_ROLES_FILE,
    OUTPUTS_DIR,
)
from src.embeddings import sanitize_candidate_record
from src.graph.llm import (
    DEFAULT_OPENROUTER_MODEL,
    _extract_json_object,
    get_llm_usage_snapshot,
    get_openrouter_api_key,
    record_llm_response_usage,
    reset_llm_usage_tracker,
)
from src.graph.workflow import run_hiremind_case

EVAL_REPORT_PATH = OUTPUTS_DIR / "eval_report.json"

REASONING_QUALITY_RUBRIC: Dict[str, Any] = {
    "scale": "1 to 5 (aligned with Rulebook Part F)",
    "method": "automated_programmatic_evidence_rubric",
    "note": (
        "Deterministic programmatic audit verifying record grounding, specificity, gap/uncertainty reporting, "
        "and decision alignment from generated text. Supplements (does not fabricate) human grading."
    ),
    "levels": {
        "1": "Wrong, unsupported, empty/errored, or invents unrecorded facts",
        "2": "Partly relevant, with major errors or omissions (1 of 4 evidence criteria met)",
        "3": "Mostly correct but vague or incomplete (2 of 4 evidence criteria met)",
        "4": "Correct and specific, with minor gaps (3 of 4 evidence criteria met)",
        "5": "Correct, specific, complete, and conclusion follows from cited evidence (4 of 4 evidence criteria met)",
    },
    "criteria_scored_cases": [
        "cites_specific_skills",
        "cites_experience_or_project",
        "cites_gaps_or_uncertainty",
        "conclusion_follows_evidence",
    ],
    "criteria_missing_info_cases": [
        "identifies_missing_field",
        "explains_impact",
        "decision_aligned",
        "avoids_fabricated_scoring",
    ],
}

_HALLUCINATION_PROBES = ("rust", "quantumcomputing", "quantumassembly")


@contextlib.contextmanager
def _isolated_eval_storage(eval_dir: Path, isolate: bool) -> Iterator[Dict[str, Optional[str]]]:
    """Redirect SQLite DB and log writes during evaluation so demo hiremind.db stays clean."""
    if not isolate:
        yield {"eval_db_path": str(db_mod.DB_FILE), "eval_log_path": str(logger_mod.LOG_FILE)}
        return

    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_db = eval_dir / "eval_hiremind.db"
    eval_log = eval_dir / "eval_hiremind.log"
    orig_db = db_mod.DB_FILE
    orig_log = logger_mod.LOG_FILE
    db_mod.DB_FILE = eval_db
    logger_mod.LOG_FILE = eval_log
    try:
        yield {"eval_db_path": str(eval_db), "eval_log_path": str(eval_log)}
    finally:
        db_mod.DB_FILE = orig_db
        logger_mod.LOG_FILE = orig_log


def _missing_fields_for_record(cand: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    if not str(cand.get("resume_text") or "").strip():
        missing.append("resume_text")
    skills = cand.get("skills")
    if not isinstance(skills, list) or len(skills) == 0:
        missing.append("skills")
    if cand.get("experience_years") is None:
        missing.append("experience_years")
    return missing


def score_reasoning_quality(
    ec: Dict[str, Any],
    cand: Dict[str, Any],
    role: Dict[str, Any],
    predicted_decision: str,
    reasoning_text: str,
) -> Dict[str, Any]:
    """Score reasoning quality (1-5) deterministically via the documented Part F evidence rubric."""
    text = str(reasoning_text or "").strip()
    lower = text.lower()
    if not text or predicted_decision not in DECISION_CLASSES:
        return {
            "score": 1,
            "route_type": "invalid_or_empty",
            "breakdown": {"valid_nonempty_output": False},
        }

    cand_skills_lower = {str(s).strip().lower() for s in (cand.get("skills") or [])}
    has_probe_hallucination = any(
        re.search(rf"\b{re.escape(probe)}\b", text, re.IGNORECASE)
        and probe not in cand_skills_lower
        for probe in _HALLUCINATION_PROBES
    )
    if has_probe_hallucination:
        return {
            "score": 1,
            "route_type": "hallucinated",
            "breakdown": {"no_hallucination": False},
        }

    missing_fields = _missing_fields_for_record(cand)
    if missing_fields:
        identifies_missing = all(mf.lower() in lower for mf in missing_fields)
        explains_impact = any(
            kw in lower
            for kw in ("missing", "skip", "skipped", "cannot", "incomplete", "pending", "empty")
        )
        decision_aligned = predicted_decision == "Hold" and ("hold" in lower)
        avoids_fabricated_scoring = not any(
            re.search(rf"\b{re.escape(bad)}\b", lower)
            for bad in ("strong fit", "5/5", "4/5", "3/5")
        )
        checks = {
            "identifies_missing_field": identifies_missing,
            "explains_impact": explains_impact,
            "decision_aligned": decision_aligned,
            "avoids_fabricated_scoring": avoids_fabricated_scoring,
        }
        met = sum(1 for v in checks.values() if v)
        score = 1 + met
        if not identifies_missing:
            score = min(score, 2)
        return {"score": score, "route_type": "missing_info", "breakdown": checks}

    req_skills = [str(s) for s in (role.get("required_skills") or [])]
    expected_matched = [r for r in req_skills if r.strip().lower() in cand_skills_lower]
    expected_missing = [r for r in req_skills if r.strip().lower() not in cand_skills_lower]

    cites_specific_skills = any(s.lower() in lower for s in req_skills) or bool(
        re.search(r"\b\d+\s*/\s*\d+\b", lower)
    )
    exp_val = cand.get("experience_years")
    proj_tokens = [
        tok
        for proj in (cand.get("projects") or [])
        for tok in re.findall(r"[a-z]{4,}", str(proj).lower())
    ]
    cites_experience_or_project = (
        (exp_val is not None and (f"{exp_val} year" in lower or f"{exp_val} yr" in lower or "experience" in lower))
        or any(tok in lower for tok in proj_tokens)
    )
    if expected_missing:
        cites_gaps_or_uncertainty = any(ms.lower() in lower for ms in expected_missing)
    else:
        cites_gaps_or_uncertainty = any(
            kw in lower
            for kw in (
                "uncertainty",
                "gap",
                "simulated",
                "advisory",
                "stability",
                "production",
                "no major gaps",
                "not authorize",
            )
        )
    conclusion_follows_evidence = (
        predicted_decision == ec["expected_decision"]
        and (predicted_decision.lower() in lower)
    )

    checks = {
        "cites_specific_skills": cites_specific_skills,
        "cites_experience_or_project": cites_experience_or_project,
        "cites_gaps_or_uncertainty": cites_gaps_or_uncertainty,
        "conclusion_follows_evidence": conclusion_follows_evidence,
    }
    score = 1 + sum(1 for v in checks.values() if v)
    return {"score": score, "route_type": "scored", "breakdown": checks}


def _aggregate_llm_execution(case_rows: List[Dict[str, Any]], usage_snap: Dict[str, Any]) -> Dict[str, Any]:
    live_total = sum(int(r.get("llm_live_calls") or 0) for r in case_rows)
    fb_total = sum(int(r.get("llm_fallback_calls") or 0) for r in case_rows)
    cases_with_fb = sum(1 for r in case_rows if int(r.get("llm_fallback_calls") or 0) > 0)
    if live_total > 0 and fb_total == 0:
        status = "LIVE_OPENROUTER"
    elif live_total > 0 and fb_total > 0:
        status = "MIXED_LIVE_AND_FALLBACK"
    else:
        status = "DETERMINISTIC_FALLBACK_NO_LIVE_LLM"
    return {
        "status": status,
        "model_id": DEFAULT_OPENROUTER_MODEL,
        "total_live_calls": live_total,
        "total_fallback_calls": fb_total,
        "cases_with_fallback": cases_with_fb,
        "token_usage": {
            "prompt_tokens": usage_snap.get("prompt_tokens", 0),
            "completion_tokens": usage_snap.get("completion_tokens", 0),
            "total_tokens": usage_snap.get("total_tokens", 0),
        },
    }


def _evaluate_system_mode(
    eval_cases: List[Dict[str, Any]],
    cand_map: Dict[str, Dict[str, Any]],
    role_map: Dict[str, Dict[str, Any]],
    include_part_g: bool,
) -> Dict[str, Any]:
    """Run all eval_cases.json cases with or without Part G Stability Auditor."""
    reset_llm_usage_tracker()
    y_true: List[str] = []
    y_pred: List[str] = []
    case_rows: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    rq_scores: List[int] = []

    stability_scores: List[float] = []
    fragile_flags = 0
    human_review_flags = 0
    ffn_preserved_count = 0
    ffn_checked_count = 0
    hypothetical_actionable_count = 0
    scored_cases_count = 0
    failed_or_empty_decisions = 0
    judge_fail_count = 0

    for ec in eval_cases:
        t0 = time.perf_counter()
        state = run_hiremind_case(
            candidate_id=ec["record_id"],
            job_id=ec["job_id"],
            include_part_g=include_part_g,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        pred = str(state.get("decision") or "")
        y_true.append(ec["expected_decision"])
        y_pred.append(pred)
        if pred not in DECISION_CLASSES:
            failed_or_empty_decisions += 1
        if state.get("judge_verdict") == "fail":
            judge_fail_count += 1

        probs = state.get("decision_probs") or {}
        audit = state.get("stability_audit") or {}
        report_obj = state.get("final_report") or {}
        llm_exec = report_obj.get("llm_execution") or {}
        if probs:
            scored_cases_count += 1
            ffn_top = max(probs, key=probs.get)
            ffn_checked_count += 1
            if pred == ffn_top:
                ffn_preserved_count += 1

        if include_part_g and audit:
            stability_scores.append(float(audit["stability_score"]))
            if audit.get("fragile_human_review"):
                fragile_flags += 1
            hyps = audit.get("hypothetical_sensitivity_experiments", {}).get("experiments", [])
            if hyps:
                hypothetical_actionable_count += 1

        if state.get("needs_human_review"):
            human_review_flags += 1

        reasoning_text = str(state.get("reasoning") or "")
        rq = score_reasoning_quality(
            ec=ec,
            cand=cand_map[ec["record_id"]],
            role=role_map[ec["job_id"]],
            predicted_decision=pred,
            reasoning_text=reasoning_text,
        )
        rq_scores.append(int(rq["score"]))

        case_rows.append(
            {
                "case_id": ec["case_id"],
                "candidate_id": ec["record_id"],
                "job_id": ec["job_id"],
                "difficulty": ec["difficulty"],
                "similar_group": ec.get("similar_group", ""),
                "expected_decision": ec["expected_decision"],
                "predicted_decision": pred,
                "correct": pred == ec["expected_decision"],
                "fit_level": state.get("fit_level", ""),
                "route_taken": (state.get("routing_flags") or {}).get("route_taken", ""),
                "stability_score": audit.get("stability_score") if include_part_g else None,
                "fragile_human_review": audit.get("fragile_human_review") if include_part_g else None,
                "needs_human_review": bool(state.get("needs_human_review")),
                "employment_authorization_granted": False,
                "judge_verdict": state.get("judge_verdict", ""),
                "judge_feedback": state.get("judge_feedback", ""),
                "retry_count": int(state.get("retry_count") or 0),
                "llm_status": llm_exec.get("status", "UNKNOWN"),
                "llm_live_calls": int(llm_exec.get("live_calls") or 0),
                "llm_fallback_calls": int(llm_exec.get("fallback_calls") or 0),
                "reasoning": reasoning_text,
                "reasoning_quality_score": rq["score"],
                "reasoning_quality_breakdown": rq["breakdown"],
                "latency_ms": elapsed_ms,
            }
        )

    usage_snap = get_llm_usage_snapshot()

    # Consistency across >=5 similar_group pairs (empty/failed predictions never count as agreed)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in case_rows:
        grp = row.get("similar_group")
        if grp:
            groups.setdefault(grp, []).append(row)

    pair_results: List[Dict[str, Any]] = []
    agreed_pairs = 0
    for grp, members in sorted(groups.items()):
        decisions = [m["predicted_decision"] for m in members]
        agreed = len(set(decisions)) == 1 and decisions[0] in DECISION_CLASSES
        if agreed:
            agreed_pairs += 1
        pair_results.append(
            {
                "similar_group": grp,
                "cases": [m["case_id"] for m in members],
                "candidates": [m["candidate_id"] for m in members],
                "job_id": members[0]["job_id"],
                "predicted_decisions": decisions,
                "expected_decisions": [m["expected_decision"] for m in members],
                "agreed": agreed,
            }
        )

    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(
        float(f1_score(y_true, y_pred, labels=DECISION_CLASSES, average="macro", zero_division=0)),
        4,
    )
    consistency_rate = round(agreed_pairs / max(1, len(pair_results)), 4)

    return {
        "include_part_g": include_part_g,
        "total_cases": len(eval_cases),
        "correct_cases": sum(1 for r in case_rows if r["correct"]),
        "failed_or_empty_decisions": failed_or_empty_decisions,
        "judge_fail_count": judge_fail_count,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "mean_reasoning_quality": round(sum(rq_scores) / max(1, len(rq_scores)), 4),
        "llm_execution_summary": _aggregate_llm_execution(case_rows, usage_snap),
        "consistency": {
            "total_pairs": len(pair_results),
            "agreed_pairs": agreed_pairs,
            "consistency_rate": consistency_rate,
            "pair_details": pair_results,
        },
        "stability": {
            "scored_cases_audited": len(stability_scores),
            "mean_stability_score": round(sum(stability_scores) / len(stability_scores), 4) if stability_scores else None,
            "min_stability_score": round(min(stability_scores), 4) if stability_scores else None,
            "fragile_cases_flagged": fragile_flags if include_part_g else None,
        },
        "human_review_flags": human_review_flags,
        "ffn_decision_preservation_rate": round(ffn_preserved_count / max(1, ffn_checked_count), 4),
        "actionability": {
            "hypothetical_sensitivity_rate_on_scored_cases": (
                round(hypothetical_actionable_count / max(1, scored_cases_count), 4)
                if include_part_g
                else 0.0
            ),
            "note": "All counterfactual sensitivity deltas are strictly labelled hypothetical and NOT candidate evidence.",
        },
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "cases": case_rows,
    }


def _evaluate_single_llm_baseline(
    eval_cases: List[Dict[str, Any]],
    cand_map: Dict[str, Dict[str, Any]],
    role_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Run Single-LLM baseline using the exact same OpenRouter model ID on raw records only.

    If OPENROUTER_API_KEY is not configured, strictly reports status=BLOCKED without faking results.
    """
    api_key = get_openrouter_api_key()
    if not api_key:
        return {
            "status": "BLOCKED",
            "executed": False,
            "model_id": DEFAULT_OPENROUTER_MODEL,
            "reason": (
                "OPENROUTER_API_KEY is not available in environment variables or Google Colab Secrets. "
                "Single-LLM baseline evaluation was NOT run; deterministic fallback is never substituted as an LLM evaluation."
            ),
            "total_cases": len(eval_cases),
            "accuracy": None,
            "macro_f1": None,
            "consistency_rate": None,
            "mean_reasoning_quality": None,
            "avg_latency_ms": None,
            "cases": [],
        }

    from langchain_openai import ChatOpenAI

    reset_llm_usage_tracker()
    llm = ChatOpenAI(
        model=DEFAULT_OPENROUTER_MODEL,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.0,
        timeout=30,
        max_retries=1,
    )

    y_true: List[str] = []
    y_pred: List[str] = []
    rows: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    rq_scores: List[int] = []
    failed_calls = 0

    for ec in eval_cases:
        cand = cand_map[ec["record_id"]]
        role = role_map[ec["job_id"]]
        sys_msg = SystemMessage(
            content=(
                "You are a hiring evaluator. Given ONLY the raw sanitized candidate record and job role, "
                "recommend Hire, Hold, or Reject with concise reasons citing matched/missing skills and experience/projects. "
                "If resume_text or skills is empty or experience_years is null, recommend Hold and name the missing field. "
                "Return strict JSON: {\"decision\": \"Hire\"|\"Hold\"|\"Reject\", \"reasoning\": \"...\"}."
            )
        )
        usr_msg = HumanMessage(
            content=f"Candidate: {json.dumps(cand)}\nRole: {json.dumps(role)}"
        )

        t0 = time.perf_counter()
        try:
            resp = llm.invoke([sys_msg, usr_msg])
            record_llm_response_usage("single_llm_baseline", resp=resp, used_fallback=False)
            parsed = _extract_json_object(str(resp.content))
            dec = str(parsed.get("decision") or "").strip().capitalize()
            if dec not in DECISION_CLASSES:
                dec = ""
            reason = str(parsed.get("reasoning") or "")
            err = "" if dec else f"Invalid decision label from Single-LLM: {parsed.get('decision')!r}"
        except Exception as exc:
            record_llm_response_usage("single_llm_baseline", used_fallback=True)
            dec = ""
            reason = ""
            err = f"{type(exc).__name__}"
        if not dec:
            failed_calls += 1
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        rq = score_reasoning_quality(
            ec=ec,
            cand=cand,
            role=role,
            predicted_decision=dec,
            reasoning_text=reason,
        )
        rq_scores.append(int(rq["score"]))

        y_true.append(ec["expected_decision"])
        y_pred.append(dec)
        rows.append(
            {
                "case_id": ec["case_id"],
                "candidate_id": ec["record_id"],
                "job_id": ec["job_id"],
                "similar_group": ec.get("similar_group", ""),
                "expected_decision": ec["expected_decision"],
                "predicted_decision": dec,
                "correct": dec == ec["expected_decision"],
                "reasoning": reason,
                "reasoning_quality_score": rq["score"],
                "reasoning_quality_breakdown": rq["breakdown"],
                "error": err,
                "latency_ms": elapsed_ms,
            }
        )

    usage_snap = get_llm_usage_snapshot()
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["similar_group"]:
            groups.setdefault(r["similar_group"], []).append(r)
    agreed = sum(
        1
        for m in groups.values()
        if len({x["predicted_decision"] for x in m}) == 1
        and m[0]["predicted_decision"] in DECISION_CLASSES
    )

    return {
        "status": "COMPLETED",
        "executed": True,
        "model_id": DEFAULT_OPENROUTER_MODEL,
        "total_cases": len(eval_cases),
        "correct_cases": sum(1 for r in rows if r["correct"]),
        "failed_calls": failed_calls,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=DECISION_CLASSES, average="macro", zero_division=0)),
            4,
        ),
        "consistency_rate": round(agreed / max(1, len(groups)), 4),
        "mean_reasoning_quality": round(sum(rq_scores) / max(1, len(rq_scores)), 4),
        "token_usage": {
            "prompt_tokens": usage_snap.get("prompt_tokens", 0),
            "completion_tokens": usage_snap.get("completion_tokens", 0),
            "total_tokens": usage_snap.get("total_tokens", 0),
        },
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "cases": rows,
    }


def run_full_evaluation(
    output_dir: Optional[Path] = None,
    isolate_storage: bool = True,
) -> Dict[str, Any]:
    """Execute full Day 4 Phase 2 evaluation and write eval_report.json."""
    eval_cases: List[Dict[str, Any]] = json.loads(
        EVAL_CASES_FILE.read_text(encoding="utf-8")
    )
    candidates = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    roles = json.loads(JOB_ROLES_FILE.read_text(encoding="utf-8"))
    cand_map = {c["candidate_id"]: sanitize_candidate_record(c) for c in candidates}
    role_map = {r["role_id"]: r for r in roles}

    target_dir = output_dir or OUTPUTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / "eval_report.json"

    with _isolated_eval_storage(target_dir, isolate=isolate_storage) as storage_info:
        with_part_g = _evaluate_system_mode(
            eval_cases, cand_map=cand_map, role_map=role_map, include_part_g=True
        )
        without_part_g = _evaluate_system_mode(
            eval_cases, cand_map=cand_map, role_map=role_map, include_part_g=False
        )

    single_llm = _evaluate_single_llm_baseline(
        eval_cases, cand_map=cand_map, role_map=role_map
    )

    rq_comparisons = [
        {
            "case_id": w["case_id"],
            "candidate_id": w["candidate_id"],
            "job_id": w["job_id"],
            "hiremind_decision": w["predicted_decision"],
            "hiremind_reasoning_quality": w["reasoning_quality_score"],
            "single_llm_decision": (
                single_llm["cases"][idx]["predicted_decision"]
                if single_llm.get("executed") and idx < len(single_llm["cases"])
                else None
            ),
            "single_llm_reasoning_quality": (
                single_llm["cases"][idx]["reasoning_quality_score"]
                if single_llm.get("executed") and idx < len(single_llm["cases"])
                else None
            ),
        }
        for idx, w in enumerate(with_part_g["cases"])
    ]

    report = {
        "eval_cases_count": len(eval_cases),
        "eval_storage": {
            "isolated": isolate_storage,
            **storage_info,
        },
        "reasoning_quality_rubric": REASONING_QUALITY_RUBRIC,
        "hiremind_with_part_g": with_part_g,
        "hiremind_without_part_g": without_part_g,
        "part_g_ablation_delta": {
            "accuracy_delta": round(with_part_g["accuracy"] - without_part_g["accuracy"], 4),
            "macro_f1_delta": round(with_part_g["macro_f1"] - without_part_g["macro_f1"], 4),
            "consistency_delta": round(
                with_part_g["consistency"]["consistency_rate"]
                - without_part_g["consistency"]["consistency_rate"],
                4,
            ),
            "reasoning_quality_delta": round(
                with_part_g["mean_reasoning_quality"] - without_part_g["mean_reasoning_quality"],
                4,
            ),
            "human_review_flags_with_part_g": with_part_g["human_review_flags"],
            "human_review_flags_without_part_g": without_part_g["human_review_flags"],
            "ffn_decision_preservation_rate": with_part_g["ffn_decision_preservation_rate"],
            "hypothetical_actionability_with_part_g": with_part_g["actionability"][
                "hypothetical_sensitivity_rate_on_scored_cases"
            ],
            "hypothetical_actionability_without_part_g": without_part_g["actionability"][
                "hypothetical_sensitivity_rate_on_scored_cases"
            ],
        },
        "reasoning_quality_comparison": rq_comparisons,
        "single_llm_baseline": single_llm,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_full_evaluation()
    summary = {
        "eval_cases_count": out["eval_cases_count"],
        "eval_storage": out["eval_storage"],
        "with_part_g": {
            k: out["hiremind_with_part_g"][k]
            for k in (
                "correct_cases",
                "failed_or_empty_decisions",
                "judge_fail_count",
                "accuracy",
                "macro_f1",
                "mean_reasoning_quality",
                "llm_execution_summary",
                "consistency",
                "stability",
                "human_review_flags",
                "ffn_decision_preservation_rate",
                "actionability",
                "avg_latency_ms",
            )
        },
        "without_part_g": {
            k: out["hiremind_without_part_g"][k]
            for k in (
                "correct_cases",
                "failed_or_empty_decisions",
                "judge_fail_count",
                "accuracy",
                "macro_f1",
                "mean_reasoning_quality",
                "llm_execution_summary",
                "consistency",
                "stability",
                "human_review_flags",
                "ffn_decision_preservation_rate",
                "actionability",
                "avg_latency_ms",
            )
        },
        "part_g_ablation_delta": out["part_g_ablation_delta"],
        "single_llm_baseline": {
            k: out["single_llm_baseline"][k]
            for k in (
                "status",
                "executed",
                "model_id",
                "reason",
                "accuracy",
                "macro_f1",
                "consistency_rate",
                "mean_reasoning_quality",
                "failed_calls",
            )
            if k in out["single_llm_baseline"]
        },
    }
    print(json.dumps(summary, indent=2))
