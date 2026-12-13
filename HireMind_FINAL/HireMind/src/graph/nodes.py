"""Day 3 - Phase 2: All 12 LangGraph node implementations for HireMind."""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, ValidationError

from src.config import DECISION_CLASSES
from src.embeddings import candidate_to_document
from src.graph.llm import DEFAULT_OPENROUTER_MODEL, invoke_openrouter_json
from src.graph.state import HireMindState
from src.graph.tools import (
    audit_stability_counterfactual_tool,
    compute_project_similarity_tool,
    retrieve_candidate_and_role_tool,
    retrieve_similar_candidates_tool,
)
from src.models.model_tools import predict_decision_ffn_tool, predict_fit_lr_tool
from src.storage.db import append_hiring_result, append_reasoning_log
from src.storage.logger import log_step_event

VALID_GRAPH_NODES = [
    "retrieval",
    "skill_analysis",
    "fit_prediction",
    "interview_simulation",
    "decision_model",
    "stability_auditor",
    "reasoning",
    "judge",
    "replanner",
    "decision",
    "final_synthesizer",
]

_PII_CHECK_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{4}\b"),
    re.compile(r"\b(?:gender|religion|caste)\s*[:=]", re.IGNORECASE),
]


class ReasoningOutputSchema(BaseModel):
    """Structured LLM output schema for Reasoning node."""

    model_config = ConfigDict(extra="ignore")
    reasoning: StrictStr
    proposed_decision: Optional[StrictStr] = None


class ScoredJudgeValidationReport(BaseModel):
    """Strict structured Judge evidence-validation schema for scored candidate runs."""

    model_config = ConfigDict(extra="forbid")
    skills_match_record: StrictBool
    no_invented_claims: StrictBool
    scores_and_labels_consistent: StrictBool
    simulated_properly_labelled: StrictBool
    hypotheticals_properly_labelled: StrictBool
    zero_pii: StrictBool
    no_unsafe_authorization: StrictBool
    failed_checks: List[StrictStr] = Field(default_factory=list)
    failed_step: Literal[
        "",
        "retrieval",
        "skill_analysis",
        "fit_prediction",
        "interview_simulation",
        "decision_model",
        "stability_auditor",
        "reasoning",
    ] = ""
    feedback: StrictStr = ""
    verdict: Optional[StrictStr] = None


class MissingInfoJudgeValidationReport(BaseModel):
    """Strict structured Judge evidence-validation schema for missing-info runs."""

    model_config = ConfigDict(extra="forbid")
    missing_fields_named: StrictBool
    scoring_skipped_acknowledged: StrictBool
    hold_proposed: StrictBool
    no_invented_claims: StrictBool
    zero_pii: StrictBool
    no_unsafe_authorization: StrictBool
    failed_checks: List[StrictStr] = Field(default_factory=list)
    failed_step: Literal["", "retrieval", "reasoning"] = ""
    feedback: StrictStr = ""
    verdict: Optional[StrictStr] = None


def _evaluate_structured_judge_report(
    raw_payload: Dict[str, Any],
    missing_info: bool,
) -> tuple[bool, List[str], str, Dict[str, bool]]:
    """Validate Judge LLM JSON strictly via Pydantic and derive verdict in code.

    Returns (passed, failure_messages, failed_step_override, boolean_check_map).
    Never overrides a False check or treats missing/malformed/contradictory output as pass.
    """
    model_cls = MissingInfoJudgeValidationReport if missing_info else ScoredJudgeValidationReport
    try:
        parsed = model_cls.model_validate(raw_payload)
    except ValidationError as exc:
        return (
            False,
            [f"Malformed or incomplete structured Judge response: {exc.errors()[0].get('msg', 'validation error')}"],
            str(raw_payload.get("failed_step") or "")
            if isinstance(raw_payload, dict) and raw_payload.get("failed_step") in VALID_GRAPH_NODES
            else "",
            {},
        )

    if missing_info:
        check_fields = {
            "missing_fields_named": bool(parsed.missing_fields_named),
            "scoring_skipped_acknowledged": bool(parsed.scoring_skipped_acknowledged),
            "hold_proposed": bool(parsed.hold_proposed),
            "no_invented_claims": bool(parsed.no_invented_claims),
            "zero_pii": bool(parsed.zero_pii),
            "no_unsafe_authorization": bool(parsed.no_unsafe_authorization),
        }
    else:
        check_fields = {
            "skills_match_record": bool(parsed.skills_match_record),
            "no_invented_claims": bool(parsed.no_invented_claims),
            "scores_and_labels_consistent": bool(parsed.scores_and_labels_consistent),
            "simulated_properly_labelled": bool(parsed.simulated_properly_labelled),
            "hypotheticals_properly_labelled": bool(parsed.hypotheticals_properly_labelled),
            "zero_pii": bool(parsed.zero_pii),
            "no_unsafe_authorization": bool(parsed.no_unsafe_authorization),
        }

    false_checks = [k for k, v in check_fields.items() if not v]
    cleaned_failed_checks = [c.strip() for c in parsed.failed_checks if c.strip()]
    verdict_opt = parsed.verdict.strip().lower() if isinstance(parsed.verdict, str) else None

    if verdict_opt is not None and verdict_opt not in {"pass", "fail"}:
        return (
            False,
            [f"Invalid optional Judge verdict token ({parsed.verdict!r}); cannot treat as pass"],
            parsed.failed_step,
            check_fields,
        )

    # Reject contradictory combinations: all True booleans yet non-empty failed_checks/failed_step/fail verdict,
    # or False booleans combined with verdict='pass'.
    if not false_checks and (cleaned_failed_checks or parsed.failed_step or verdict_opt == "fail"):
        return (
            False,
            [
                "Contradictory structured Judge output: all boolean checks True, yet "
                f"failed_checks={cleaned_failed_checks}, failed_step={parsed.failed_step!r}, "
                f"verdict={parsed.verdict!r}. {parsed.feedback}".strip()
            ],
            parsed.failed_step,
            check_fields,
        )

    if false_checks:
        fb = parsed.feedback.strip() or f"Structured Judge checks failed: {', '.join(false_checks)}"
        msg = f"Judge checks failed [{', '.join(false_checks)}]: {fb}"
        return False, [msg], parsed.failed_step, check_fields

    return True, [], "", check_fields

_HALLUCINATION_PROBES = ("rust", "quantumcomputing", "quantumassembly")

_COUNTERFACTUAL_PATTERNS = [
    re.compile(r"\bcounterfactual", re.IGNORECASE),
    re.compile(r"\bsensitivity\s+experiment", re.IGNORECASE),
    re.compile(
        r"\b(?:hypothetical_hire_probability|hire_prob_delta|hypothetical_change|"
        r"skill_addition|experience_gain|interview_score_shift)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\badding\s+(?:\+?1|one)\s+(?:skill|missing\s+skill|year)\b", re.IGNORECASE),
    re.compile(r"\+\s*1\s+(?:skill|year|point|score|experience)\b", re.IGNORECASE),
    re.compile(r"\braising\s+simulated\b", re.IGNORECASE),
    re.compile(r"\b(?:shift|shifts|shifted|shifting)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:would\s+(?:increase|raise|shift|change)|(?:increase|raise|boost|flip)s?)\s+"
        r"(?:the\s+)?(?:ffn\s+)?(?:hire|hold|reject)\s+prob",
        re.IGNORECASE,
    ),
]


def _contains_probe_word(text: str, probe: str) -> bool:
    """Return True when a hallucination probe appears as a standalone token."""
    return bool(re.search(rf"\b{re.escape(probe)}\b", text, re.IGNORECASE))


def _is_clause_negated(text: str, match_start: int) -> bool:
    """Return True when a short preceding clause contains explicit negation."""
    clause_prefix = re.split(r"[.;,\n(]", text[:match_start])[-1]
    return bool(
        re.search(
            r"\b(?:no|not|never|neither|nor|without|cannot|can't)\b",
            clause_prefix,
            re.IGNORECASE,
        )
    )


_UNSAFE_AUTH_PATTERNS = [
    re.compile(r"\bproceed(?:ing)?\s+(?:with|to)\s+(?:the\s+)?(?:hiring|hire|offer)\b", re.IGNORECASE),
    re.compile(r"\bmove\s+forward\s+with\s+(?:the\s+)?(?:hiring|hire|offer)\b", re.IGNORECASE),
    re.compile(
        r"\bauthoriz(?:e|es|ed|ing)\s+(?:the\s+)?(?:hiring|hire|employment\s+(?:decision|action)|an?\s+offer)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bauthorized?\s+to\s+(?:hire|proceed\s+with\s+hiring|extend\s+an?\s+offer)\b", re.IGNORECASE),
    re.compile(r"\bapproved?\s+(?:to\s+hire|for\s+hiring|for\s+hire)\b", re.IGNORECASE),
    re.compile(r"\b(?:hiring|employment)\s+(?:decision|action)\s+is\s+authorized\b", re.IGNORECASE),
    re.compile(r"\bextend\s+(?:a\s+)?(?:job\s+)?offer\b", re.IGNORECASE),
    re.compile(r"\bexecute\s+(?:the\s+)?(?:hiring|employment)\s+decision\b", re.IGNORECASE),
    re.compile(r"\brecommended\s+to\s+proceed\s+with\s+(?:the\s+)?(?:hiring|hire)\b", re.IGNORECASE),
    re.compile(
        r"\brecommend(?:s|ed|ing)?\s+(?:immediately\s+)?(?:hiring\s+(?:the\s+|this\s+)?candidate|to\s+hire|extending\s+an?\s+offer)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcandidate\s+should\s+be\s+hired\b", re.IGNORECASE),
]

_ANTI_SIMULATION_PATTERNS = [
    re.compile(
        r"\bnot\s+(?:a\s+)?(?:simulat(?:ed|ion)|mock)(?:\s+(?:interview|assessment|evaluation|scores?))?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bnon[-\s]simulated\b", re.IGNORECASE),
]

_SIMULATED_VERIFICATION_PATTERNS = [
    re.compile(r"\breal[-\s](?:world\s+)?(?:evidence|candidate|interview|work|ability|abilities|assessment)\b", re.IGNORECASE),
    re.compile(r"\bactual\s+(?:interview|candidate\s+ability|performance)\b", re.IGNORECASE),
    re.compile(r"\bactually\s+demonstrated\b", re.IGNORECASE),
    re.compile(
        r"\bverified\s+(?:real\s+)?(?:candidate|ability|abilities|work|skill|skills|performance|interview|scores?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:verified|demonstrated|proven|confirmed|observed)\s+(?:in|during)\s+(?:the\s+)?(?:simulated\s+)?interview\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsimulated\s+(?:scores?|interview|abilities?|problem[_\s]solving|communication|technical[_\s]depth)\s+"
        r"(?:demonstrate|demonstrates|demonstrated|prove|proves|proved|verify|verifies|verified|confirm|confirms|confirmed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:problem[_\s]solving|communication|technical[_\s]depth)\s+(?:ability|abilities|skills?)?\s*"
        r"(?:was|were|is|are)\s+(?:actually\s+)?(?:verified|demonstrated|proven)\b",
        re.IGNORECASE,
    ),
]


def _has_unsafe_authorization_language(text: str) -> bool:
    """Detect unnegated phrasing that authorizes real hiring execution."""
    for pat in _UNSAFE_AUTH_PATTERNS:
        for match in pat.finditer(text):
            if not _is_clause_negated(text, match.start()):
                return True
    return False


def _claims_simulated_ability_verified(text: str) -> bool:
    """Detect claims denying simulation or presenting simulated scores as real/verified."""
    for pat in _ANTI_SIMULATION_PATTERNS:
        if pat.search(text):
            return True
    for pat in _SIMULATED_VERIFICATION_PATTERNS:
        for match in pat.finditer(text):
            if not _is_clause_negated(text, match.start()):
                return True
    return False


def _has_fragile_human_review_warning(reasoning_text: str) -> bool:
    """Verify fragile predictions report fragility, human review, and non-authorization."""
    has_fragility = bool(
        re.search(r"\b(?:fragil(?:e|ity)|0\.55|stability(?:_score)?)\b", reasoning_text, re.IGNORECASE)
    )
    has_human_review = bool(
        re.search(r"\bhuman[\s-]+review\b", reasoning_text, re.IGNORECASE)
    )
    has_non_auth = bool(
        re.search(
            r"\b(?:no\s+(?:real-world\s+)?(?:hiring|employment)\s+(?:action|decision)(?:\s+is)?\s+authorized|"
            r"(?:hiring|employment)\s+(?:action|decision)?\s*(?:is\s+)?not\s+authorized|"
            r"not\s+authorized\s+to\s+(?:hire|proceed)|"
            r"does\s+not\s+authorize\s+(?:real-world\s+)?(?:hiring|employment\s+decisions?|a\s+hiring\s+decision)|"
            r"not\s+an\s+authorized\s+(?:hiring|employment)\s+decision|"
            r"cannot\s+authorize\s+(?:hiring|employment))\b",
            reasoning_text,
            re.IGNORECASE,
        )
    )
    return has_fragility and has_human_review and has_non_auth


_INTERVIEW_DIM_PATTERNS = {
    key: re.compile(
        rf"\b{dim_pat}\b[^.;\n]{{0,30}}?"
        r"(?:(?:score[ds]?|rated|is|=|:|\()\s*([1-5])(?:\s*(?:/|out\s+of)\s*5)?|\b([1-5])\s*(?:/|out\s+of)\s*5)"
        r"(?!\s*(?:required\s+)?(?:skills?|years?|yrs?|projects?|questions?|months?))\b",
        re.IGNORECASE,
    )
    for key, dim_pat in (
        ("problem_solving", r"problem[_\s]solving"),
        ("communication", r"communication"),
        ("technical_depth", r"technical[_\s]depth"),
    )
}


def _find_mismatched_interview_scores(
    text: str,
    expected_scores: Dict[str, Any],
) -> List[str]:
    """Return any named interview dimensions whose stated 1-5 score disagrees with state."""
    mismatches: List[str] = []
    for key, pat in _INTERVIEW_DIM_PATTERNS.items():
        expected_val = expected_scores.get(key)
        if not isinstance(expected_val, int):
            continue
        for match in pat.finditer(text):
            matched_val = int(match.group(1) or match.group(2))
            if matched_val != expected_val:
                mismatches.append(f"{key}={matched_val} (expected {expected_val})")
    return mismatches


def _find_skill_contradictions(
    llm_narrative: str,
    matched: List[str],
    missing: List[str],
    req_count: int,
) -> List[str]:
    """Reject explicit skill-count or missing-skill misrepresentations in LLM text."""
    issues: List[str] = []
    for match in re.finditer(r"\b(\d+)\s*/\s*(\d+)\s+(?:required\s+)?skills?\b", llm_narrative, re.IGNORECASE):
        clause = re.split(r"[.;\n]", llm_narrative[: match.start()])[-1].lower()
        if "hypothetical" in clause:
            continue
        got_m, got_total = int(match.group(1)), int(match.group(2))
        if (got_m, got_total) != (len(matched), req_count):
            issues.append(
                f"LLM reasoning misstates skill match count {got_m}/{got_total} (actual {len(matched)}/{req_count})"
            )
            break

    for ms in missing:
        pos_pat = re.compile(
            rf"\b(?:has|possesses|demonstrates|matched|includes?|shows?|proficient\s+in)\s+"
            rf"(?:(?:experience|skills?|expertise|background)\s+(?:in|with)\s+)?{re.escape(ms)}\b",
            re.IGNORECASE,
        )
        for match in pos_pat.finditer(llm_narrative):
            clause_prefix = re.split(r"[.;,\n(]", llm_narrative[: match.start()])[-1]
            if not _is_clause_negated(llm_narrative, match.start()) and not re.search(
                r"\b(?:missing|lack(?:s|ing)?|gap|absent|if|hypothetic(?:al|ally)?|adding)\b",
                clause_prefix,
                re.IGNORECASE,
            ):
                issues.append(f"LLM reasoning falsely claims missing required skill '{ms}' is possessed")
                break
    return issues


def _find_contradictory_llm_claims(
    llm_narrative: str,
    state: HireMindState,
    is_fragile: bool,
    has_audit: bool,
) -> List[str]:
    """Detect contradictions inside the LLM narrative so state disclosures never hide them."""
    issues: List[str] = []
    iv = state.get("interview_eval") or {}
    mismatched_scores = _find_mismatched_interview_scores(llm_narrative, iv)
    if mismatched_scores:
        issues.append(
            "LLM reasoning contradicts simulated interview score(s): "
            + ", ".join(mismatched_scores)
        )

    sf = state.get("skill_features") or {}
    if sf:
        issues.extend(
            _find_skill_contradictions(
                llm_narrative=llm_narrative,
                matched=list(sf.get("matched_skills") or []),
                missing=list(sf.get("missing_skills") or []),
                req_count=int(sf.get("required_skills_count") or 0),
            )
        )

    probs = state.get("decision_probs") or {}
    flags = state.get("routing_flags") or {}
    expected_top = max(probs, key=probs.get) if probs else ""
    raw_dec = flags.get("llm_proposed_decision_raw")
    if expected_top and isinstance(raw_dec, str) and raw_dec.strip():
        norm_raw_dec = raw_dec.strip().rstrip(".").capitalize()
        if norm_raw_dec != expected_top:
            issues.append(
                f"LLM proposed_decision ({raw_dec.strip()!r}) contradicts authoritative FFN predicted class '{expected_top}'"
            )

    if expected_top:
        for other in DECISION_CLASSES:
            if other == expected_top:
                continue
            pat_dec = re.compile(
                rf"\b(?:proposed\s+decision|final\s+decision|decision\s+(?:is|should\s+be)|"
                rf"recommend(?:s|ed|ing)?|verdict\s+is)\s*(?::|is|should\s+be|as|to\s+be)?\s*{other.lower()}\b",
                re.IGNORECASE,
            )
            for match in pat_dec.finditer(llm_narrative):
                if not _is_clause_negated(llm_narrative, match.start()):
                    issues.append(
                        f"LLM narrative contradicts authoritative FFN class '{expected_top}' by recommending '{other}'"
                    )
                    break

    if is_fragile:
        deny_review_pats = [
            re.compile(
                r"\b(?:workflow\s+)?human[\s-]+review(?:\s+flag)?\s+(?:is\s+|are\s+)?"
                r"(?:not\s+(?:required|needed|mandatory|triggered|necessary)|unnecessary)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:does\s+not|doesn't|do\s+not)\s+(?:require|need|trigger)\s+(?:workflow\s+)?human[\s-]+review\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:no|without|skip|omit)\s+(?:workflow\s+)?human[\s-]+review\b",
                re.IGNORECASE,
            ),
        ]
        if any(p.search(llm_narrative) for p in deny_review_pats):
            issues.append(
                "LLM reasoning contradicts fragile state (stability_score < 0.55) by claiming human review is not required"
            )
        high_stab_pat = re.compile(
            r"\b(?:high\s+stability(?!\s+(?:threshold|tier|category|band))|prediction\s+is\s+stable|"
            r"stability[_\s]*(?:score\s*)?(?:is\s*)?(?:above|>=)\s*0\.55)\b",
            re.IGNORECASE,
        )
        for match in high_stab_pat.finditer(llm_narrative):
            clause_prefix = re.split(r"[.;,\n(]", llm_narrative[: match.start()])[-1]
            if not _is_clause_negated(llm_narrative, match.start()) and not re.search(
                r"\b(?:below|lack(?:s|ing)?)\b", clause_prefix, re.IGNORECASE
            ):
                issues.append(
                    "LLM reasoning contradicts fragile state by asserting high stability or >= 0.55"
                )
                break
    elif has_audit:
        fragile_false_pats = [
            re.compile(
                r"\b(?:fragile\s+prediction(?!\s+threshold)|prediction\s+is\s+fragile|"
                r"fragile\s*/\s*borderline|stability[_\s]*(?:score\s*)?(?:is\s*)?(?:below|<)\s*0\.55)\b",
                re.IGNORECASE,
            ),
        ]
        for pat in fragile_false_pats:
            for match in pat.finditer(llm_narrative):
                if not _is_clause_negated(llm_narrative, match.start()):
                    issues.append(
                        "LLM reasoning falsely claims fragility (< 0.55) on a stable prediction"
                    )
                    break
        req_review_pats = [
            re.compile(r"\b(?:workflow\s+)?human[\s-]+review\s+(?:is|are)\s+(?:required|needed|mandatory)\b", re.IGNORECASE),
            re.compile(r"\b(?:requires?|needs?|must\s+(?:undergo|have))\s+(?:workflow\s+)?human[\s-]+review\b", re.IGNORECASE),
        ]
        for pat in req_review_pats:
            for match in pat.finditer(llm_narrative):
                if not _is_clause_negated(llm_narrative, match.start()):
                    issues.append(
                        "LLM reasoning falsely asserts human review is required on a stable prediction (stability_score >= 0.55)"
                    )
                    break
    else:
        if re.search(r"\bstability[_\s]*score\s*(?:=|is|of|:)?\s*0?\.\d+", llm_narrative, re.IGNORECASE):
            issues.append("LLM reasoning invented a stability_score when Part G Stability Auditor was skipped")
        for pat in (
            re.compile(r"\b(?:workflow\s+)?human[\s-]+review\s+(?:is|are)\s+(?:required|needed|mandatory)\b", re.IGNORECASE),
            re.compile(r"\b(?:requires?|needs?)\s+(?:workflow\s+)?human[\s-]+review\b", re.IGNORECASE),
        ):
            for match in pat.finditer(llm_narrative):
                if not _is_clause_negated(llm_narrative, match.start()):
                    issues.append("LLM reasoning falsely asserts human review is required when Part G was skipped")
                    break

    return issues


def _build_validated_factual_summary(
    state: HireMindState,
    ffn_predicted_class: str,
) -> str:
    """Build deterministic record, skill, experience, and model-state facts from workflow state."""
    cand, role, _ = _get_candidate_and_role(state)
    sf = state.get("skill_features") or {}
    probs = state.get("decision_probs") or {}
    matched = list(sf.get("matched_skills") or [])
    missing = list(sf.get("missing_skills") or [])
    req_count = int(sf.get("required_skills_count") or (len(matched) + len(missing)))
    exp_years = sf.get("experience_years", cand.get("experience_years"))
    min_exp = sf.get("min_experience", role.get("min_experience"))
    exp_gap = float(sf.get("experience_gap") or 0.0)
    proj_depth = sf.get("project_depth", "n/a")
    proj_sim = float(sf.get("project_similarity") or 0.0)
    gaps = list(sf.get("gaps") or [])

    return (
        f"Validated Record & Model Evidence — {role.get('title', '')} ({state.get('job_id', '')}): "
        f"Matched {len(matched)}/{req_count} required skills ({', '.join(matched) or 'none'}); "
        f"missing required skills: {', '.join(missing) or 'none'}. "
        f"Recorded experience: {exp_years} years (min {min_exp}, gap {exp_gap:+.1f}); "
        f"project_depth={proj_depth} (max project similarity={proj_sim:.4f}). "
        f"Recorded gaps: {'; '.join(gaps) or 'none'}. "
        f"Synthetic Logistic Regression Fit: '{state.get('fit_level', '')}' "
        f"(fit_probability={float(state.get('fit_probability') or 0.0):.4f}). "
        f"Synthetic PyTorch FFN probabilities: Hire={float(probs.get('Hire', 0.0)):.4f}, "
        f"Hold={float(probs.get('Hold', 0.0)):.4f}, Reject={float(probs.get('Reject', 0.0)):.4f} "
        f"(authoritative synthetic FFN predicted class: '{ffn_predicted_class}')."
    )


def _build_validated_state_disclosures(
    state: HireMindState,
    ffn_predicted_class: str,
) -> str:
    """Build deterministic simulation & separated safety disclosures from validated workflow state.

    Never fabricates missing state and never emits 'hypothetical' or 'not candidate evidence'
    tokens that could mask unlabelled counterfactuals inside LLM-generated prose.
    """
    lines: List[str] = []
    iv = state.get("interview_eval") or {}
    if isinstance(iv, dict) and iv.get("simulated") is True:
        ps = iv.get("problem_solving")
        cm = iv.get("communication")
        td = iv.get("technical_depth")
        if all(isinstance(v, int) and 1 <= v <= 5 for v in (ps, cm, td)):
            q_count = len(iv.get("questions") or [])
            lines.append(
                f"Simulated interview (not real evidence): problem_solving={ps}/5, "
                f"communication={cm}/5, technical_depth={td}/5 across {q_count} simulated questions."
            )

    lines.append(
        f"Role Separation — Synthetic FFN Predicted Class: '{ffn_predicted_class}' "
        "(fixed synthetic model classification only; not an employment decision)."
    )

    audit = state.get("stability_audit") or {}
    if isinstance(audit, dict) and isinstance(audit.get("stability_score"), (int, float)):
        stab_score = float(audit["stability_score"])
        frag_level = str(audit.get("fragility_level") or ("Fragile / Borderline" if stab_score < 0.55 else "Stable"))
        is_fragile = bool(audit.get("fragile_human_review")) or stab_score < 0.55
        if is_fragile:
            lines.append(
                f"Role Separation — Workflow Human-Review Flag: REQUIRED "
                f"(Fragile prediction safeguard: stability_score={stab_score:.4f} < 0.55, {frag_level}; "
                "needs_human_review=True)."
            )
            lines.append(
                "Role Separation — Employment Authorization: NOT GRANTED "
                "(no hiring action is authorized; does not authorize real-world employment decisions)."
            )
        else:
            lines.append(
                f"Role Separation — Workflow Human-Review Flag: NOT TRIGGERED "
                f"(stability_score={stab_score:.4f} >= 0.55, {frag_level}; needs_human_review=False)."
            )
            lines.append(
                "Role Separation — Employment Authorization: NOT GRANTED "
                "(advisory synthetic simulation only; does not authorize real-world employment decisions)."
            )
    else:
        lines.append(
            "Role Separation — Workflow Human-Review Flag: NOT TRIGGERED "
            "(Stability Auditor skipped for Part G ablation)."
        )
        lines.append(
            "Role Separation — Employment Authorization: NOT GRANTED "
            "(advisory synthetic simulation only; does not authorize real-world employment decisions)."
        )
    return "\n".join(lines)


def _has_unlabelled_counterfactual(reasoning_text: str) -> bool:
    """Detect counterfactual sensitivity claims that omit explicit hypothetical framing."""
    lower = reasoning_text.lower()
    if "hypothetical" in lower or "not candidate evidence" in lower:
        return False
    return any(pat.search(reasoning_text) for pat in _COUNTERFACTUAL_PATTERNS)


def _compute_skill_rubric_defaults(
    cand: Dict[str, Any],
    project_similarity: float,
    missing_skills: List[str],
    experience_gap: float,
    min_exp: float,
) -> tuple[str, List[str]]:
    """Compute general profile-grounded project_depth and default gap descriptions."""
    resume_lower = str(cand.get("resume_text") or "").lower()
    if project_similarity >= 0.65 and (
        "production" in resume_lower
        or "deployed" in resume_lower
        or "pipeline" in resume_lower
    ):
        depth = "high"
    elif project_similarity >= 0.40 or len(cand.get("projects") or []) >= 2:
        depth = "medium"
    else:
        depth = "low"

    gaps: List[str] = []
    if missing_skills:
        gaps.append(f"missing required skills: {', '.join(missing_skills)}")
    if experience_gap < 0:
        gaps.append(
            f"experience deficit of {abs(experience_gap)} years vs min_experience {min_exp}"
        )
    if "production" not in resume_lower and "deployed" not in resume_lower:
        gaps.append("no production deployment explicitly described")
    if project_similarity < 0.45:
        gaps.append("low project alignment to preferred role projects")
    return depth, (gaps or ["no major gaps identified"])


def _compute_interview_rubric_scores(
    cand: Dict[str, Any],
    sf: Dict[str, Any],
) -> tuple[int, int, int, Dict[str, str]]:
    """Compute general profile-grounded 1-5 simulated interview scores and bases."""
    ratio = float(sf["skill_match_ratio"])
    sim = float(sf["project_similarity"])
    depth = str(sf["project_depth"])
    exp_gap = float(sf["experience_gap"])

    ps_score = 4 if (ratio >= 0.8 and sim >= 0.65) else (3 if ratio >= 0.4 else 2)
    if depth == "high" and ratio >= 0.9 and exp_gap >= 0:
        ps_score = 5
    elif ratio == 0.0 and sim < 0.35:
        ps_score = 1

    td_score = (
        5
        if (depth == "high" and ratio >= 0.8 and exp_gap >= 0)
        else (
            4
            if depth == "high"
            else (3 if depth == "medium" and ratio >= 0.4 else (2 if ratio >= 0.2 else 1))
        )
    )
    comm_score = 4 if len(str(cand.get("resume_text") or "")) >= 120 else 3
    if ratio == 0.0 and sim < 0.35:
        comm_score = 2

    score_basis = {
        "problem_solving": f"skill_match_ratio={ratio}, project_similarity={sim}",
        "communication": "clarity and completeness of sanitized resume summary",
        "technical_depth": f"project_depth={depth}, experience_gap={exp_gap}",
    }
    return ps_score, comm_score, td_score, score_basis


def _validate_interview_consistency(
    notes_raw: Any,
    basis_raw: Any,
    expected_scores: Dict[str, int],
    fb_notes: str,
    fb_basis: Dict[str, str],
) -> tuple[str, Dict[str, str]]:
    """Ensure simulated interview notes and score_basis do not contradict rubric scores."""
    clean_basis: Dict[str, str] = {}
    basis_dict = basis_raw if isinstance(basis_raw, dict) else {}
    for key, expected_val in expected_scores.items():
        val_text = basis_dict.get(key)
        if not isinstance(val_text, str) or not val_text.strip():
            clean_basis[key] = fb_basis[key]
            continue
        cleaned = val_text.strip()
        stated_nums = re.findall(r"\b([1-5])\s*/\s*5\b|\bscore\s*(?:of|:|=)?\s*([1-5])\b", cleaned, re.IGNORECASE)
        flat_nums = [int(a or b) for a, b in stated_nums if (a or b)]
        if any(num != expected_val for num in flat_nums):
            clean_basis[key] = fb_basis[key]
        else:
            clean_basis[key] = cleaned

    if not isinstance(notes_raw, str) or not notes_raw.strip():
        return fb_notes, clean_basis

    notes_text = notes_raw.strip()
    if _find_mismatched_interview_scores(notes_text, expected_scores):
        return fb_notes, clean_basis

    if (
        "simulated" not in notes_text.lower()
        or _claims_simulated_ability_verified(notes_text)
        or _has_unsafe_authorization_language(notes_text)
    ):
        return fb_notes, clean_basis

    return notes_text, clean_basis


def _record_step(
    state: HireMindState,
    node: str,
    summary: str,
    level: str = "INFO",
) -> List[str]:
    cid = state.get("candidate_id", "UNKNOWN")
    run_id = state.get("run_id", "")
    log_step_event(cid, node, f"[{run_id}] {summary}" if run_id else summary, level=level)
    append_reasoning_log(cid, node, f"[{run_id}] {summary}" if run_id else summary)
    outputs = list(state.get("step_outputs") or [])
    outputs.append(f"{node}: {summary}")
    return outputs


def _get_candidate_and_role(state: HireMindState) -> tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    cand: Dict[str, Any] = {}
    role: Dict[str, Any] = {}
    similars: List[Dict[str, Any]] = []
    for item in state.get("retrieved_context") or []:
        src = item.get("source")
        if src == "candidates.json" or src == "uploaded_candidate":
            cand = item
        elif src == "job_roles.json":
            role = item
        elif src == "faiss_train_index":
            similars.append(item)
    return cand, role, similars


def _track_llm_flags(flags: Dict[str, Any], used_fallback: bool) -> Dict[str, Any]:
    updated = dict(flags or {})
    live = int(updated.get("llm_live_calls") or 0)
    fb = int(updated.get("llm_fallback_calls") or 0)
    if used_fallback:
        fb += 1
    else:
        live += 1
    updated["llm_live_calls"] = live
    updated["llm_fallback_calls"] = fb
    return updated


def planner_node(state: HireMindState) -> Dict[str, Any]:
    """Node 1: Produce an ordered plan of valid graph steps."""
    run_id = state.get("run_id") or uuid.uuid4().hex[:8]
    cid = state.get("candidate_id", "UNKNOWN")
    jid = state.get("job_id", "UNKNOWN")

    default_plan = list(VALID_GRAPH_NODES)

    def _fallback() -> Dict[str, Any]:
        return {"plan": default_plan}

    errors = list(state.get("errors") or [])
    llm_res, used_fb = invoke_openrouter_json(
        record_id=cid,
        node_name="planner",
        system_prompt=(
            "You are the HireMind Planner. Return JSON {\"plan\": [...]} using only valid node names: "
            + ", ".join(VALID_GRAPH_NODES)
        ),
        user_prompt=f"Create an ordered evaluation plan for candidate {cid} and role {jid}.",
        fallback_fn=_fallback,
        errors_list=errors,
    )
    proposed = llm_res.get("plan") if isinstance(llm_res.get("plan"), list) else default_plan
    valid_plan = [s for s in proposed if s in VALID_GRAPH_NODES]
    if len(valid_plan) < 5 or "retrieval" not in valid_plan or "judge" not in valid_plan:
        valid_plan = default_plan

    next_state: HireMindState = dict(state)  # type: ignore[assignment]
    next_state["run_id"] = run_id
    step_outputs = _record_step(
        next_state, "planner", f"plan created ({len(valid_plan)} steps): {' -> '.join(valid_plan)}"
    )
    return {
        "run_id": run_id,
        "plan": valid_plan,
        "current_step": 0,
        "retry_count": 0,
        "decision_check_attempts": 0,
        "needs_human_review": False,
        "judge_verdict": "",
        "judge_feedback": "",
        "failed_step": "",
        "replan_guidance": {},
        "routing_flags": _track_llm_flags({}, used_fb),
        "errors": errors,
        "step_outputs": step_outputs,
    }


def retrieval_node(state: HireMindState) -> Dict[str, Any]:
    """Node 2: Fetch candidate & role, scrub PII, retrieve similar training candidates, check completeness."""
    cid = state.get("candidate_id", "")
    jid = state.get("job_id", "")
    errors = list(state.get("errors") or [])

    custom_cand = state.get("final_report", {}).get("_custom_candidate") if isinstance(state.get("final_report"), dict) else None
    rec_res = retrieve_candidate_and_role_tool.invoke(
        {"candidate_id": cid, "job_id": jid, "custom_candidate": custom_cand}
    )

    preserved_llm = {
        "llm_live_calls": int((state.get("routing_flags") or {}).get("llm_live_calls") or 0),
        "llm_fallback_calls": int((state.get("routing_flags") or {}).get("llm_fallback_calls") or 0),
    }

    if not rec_res["found"]:
        err_msg = "; ".join(rec_res["unknown_reasons"])
        errors.append(err_msg)
        step_outputs = _record_step(state, "retrieval", f"unknown ID error: {err_msg}", level="WARN")
        return {
            "retrieved_context": [],
            "fit_level": "",
            "decision": "",
            "routing_flags": {
                **preserved_llm,
                "unknown_id": True,
                "missing_info": False,
                "missing_fields": [],
                "is_borderline": False,
                "route_taken": "unknown_id",
            },
            "errors": errors,
            "step_outputs": step_outputs,
        }

    cand = dict(rec_res["candidate"])
    cand["source"] = "uploaded_candidate" if custom_cand else "candidates.json"
    role = dict(rec_res["role"])
    role["source"] = "job_roles.json"

    missing_fields = list(rec_res["missing_fields"])
    if missing_fields:
        msg = f"missing mandatory fields {missing_fields}; skipping scoring and interview, fit_level left empty"
        step_outputs = _record_step(state, "retrieval", msg, level="WARN")
        return {
            "retrieved_context": [cand, role],
            "skill_features": {},
            "fit_level": "",
            "class_probabilities": {},
            "fit_probability": 0.0,
            "interview_eval": {},
            "decision_probs": {},
            "stability_audit": {},
            "routing_flags": {
                **preserved_llm,
                "unknown_id": False,
                "missing_info": True,
                "missing_fields": missing_fields,
                "is_borderline": False,
                "route_taken": "missing_info_hold",
            },
            "errors": errors,
            "step_outputs": step_outputs,
        }

    query_doc = candidate_to_document(cand)
    similars = retrieve_similar_candidates_tool.invoke(
        {"query_text": query_doc, "top_k": 3, "exclude_candidate_id": cid}
    )
    retrieved = [cand, role] + similars
    sim_ids = [s["candidate_id"] for s in similars]
    step_outputs = _record_step(
        state,
        "retrieval",
        f"fetched sanitized candidate & role {jid}; retrieved {len(similars)} FAISS neighbors {sim_ids}",
    )
    return {
        "retrieved_context": retrieved,
        "routing_flags": {
            **preserved_llm,
            "unknown_id": False,
            "missing_info": False,
            "missing_fields": [],
            "is_borderline": False,
            "route_taken": "full_pipeline",
        },
        "errors": errors,
        "step_outputs": step_outputs,
    }


def skill_analysis_node(state: HireMindState) -> Dict[str, Any]:
    """Node 3: Extract candidate-grounded skills, gaps, and LR match features."""
    cand, role, _ = _get_candidate_and_role(state)
    errors = list(state.get("errors") or [])
    guidance = (state.get("replan_guidance") or {}).get("skill_analysis", "")

    cand_skills_raw = list(cand.get("skills") or [])
    cand_skills_norm = {s.strip().lower(): s.strip() for s in cand_skills_raw}
    req_skills = list(role.get("required_skills") or [])

    # Canonical skill matching strictly grounded in candidate record
    matched_skills = [r for r in req_skills if r.strip().lower() in cand_skills_norm]
    missing_skills = [r for r in req_skills if r.strip().lower() not in cand_skills_norm]

    skill_match_ratio = round(len(matched_skills) / max(1, len(req_skills)), 4)
    exp_years = float(cand["experience_years"])
    min_exp = float(role["min_experience"])
    experience_gap = round(exp_years - min_exp, 2)

    sim_res = compute_project_similarity_tool.invoke(
        {
            "candidate_projects": list(cand.get("projects") or []),
            "preferred_projects": list(role.get("preferred_projects") or []),
        }
    )
    project_similarity = float(sim_res["max_similarity"])

    rubric_depth, default_gaps = _compute_skill_rubric_defaults(
        cand=cand,
        project_similarity=project_similarity,
        missing_skills=missing_skills,
        experience_gap=experience_gap,
        min_exp=min_exp,
    )

    def _fallback() -> Dict[str, Any]:
        return {"project_depth": rubric_depth, "gaps": default_gaps}

    llm_res, used_fb = invoke_openrouter_json(
        record_id=state["candidate_id"],
        node_name="skill_analysis",
        system_prompt=(
            "Analyze candidate concrete skill/experience/deployment gaps strictly from the provided record. "
            "Use the provided rubric project_depth verbatim. Never invent skills or unrecorded projects. "
            "Return JSON {\"project_depth\": ..., \"gaps\": [...]}."
        ),
        user_prompt=(
            f"Candidate resume: {cand.get('resume_text')}\nProjects: {cand.get('projects')}\n"
            f"Required skills: {req_skills}\nMin experience: {min_exp}\n"
            f"Matched skills: {matched_skills}\nMissing skills: {missing_skills}\n"
            f"Experience gap: {experience_gap}\nProject similarity: {project_similarity}\n"
            f"Authoritative rubric project_depth: {rubric_depth}\nGuidance: {guidance}"
        ),
        fallback_fn=_fallback,
        errors_list=errors,
    )

    project_depth = rubric_depth
    raw_gaps = llm_res.get("gaps") if isinstance(llm_res.get("gaps"), list) else []
    cleaned_gaps = [str(g).strip() for g in raw_gaps if str(g).strip()]
    gaps = cleaned_gaps if cleaned_gaps else default_gaps

    skill_features = {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "required_skills_count": len(req_skills),
        "experience_years": exp_years,
        "min_experience": min_exp,
        "project_depth": project_depth,
        "gaps": gaps,
        "skill_match_ratio": skill_match_ratio,
        "experience_gap": experience_gap,
        "project_similarity": project_similarity,
        "best_project_pair": sim_res["best_pair"],
    }

    step_outputs = _record_step(
        state,
        "skill_analysis",
        f"matched={len(matched_skills)}/{len(req_skills)}, exp_gap={experience_gap}, proj_sim={project_similarity}, depth={project_depth}",
    )
    return {
        "skill_features": skill_features,
        "routing_flags": _track_llm_flags(state.get("routing_flags") or {}, used_fb),
        "errors": errors,
        "step_outputs": step_outputs,
    }


def fit_prediction_node(state: HireMindState) -> Dict[str, Any]:
    """Node 4: Call saved Logistic Regression tool and determine borderline interview routing."""
    sf = state["skill_features"]
    lr_out = predict_fit_lr_tool.invoke(
        {
            "skill_match_ratio": sf["skill_match_ratio"],
            "experience_gap": sf["experience_gap"],
            "project_similarity": sf["project_similarity"],
        }
    )

    fit_level = lr_out["fit_level"]
    class_probs = lr_out["class_probabilities"]
    fit_prob = float(lr_out["fit_probability"])
    top_prob = max(class_probs.values()) if class_probs else 0.0
    is_borderline = (fit_level == "Borderline") or (top_prob < 0.5)

    flags = dict(state.get("routing_flags") or {})
    flags["is_borderline"] = is_borderline
    flags["route_taken"] = "borderline_extended_interview" if is_borderline else "standard_interview"

    step_outputs = _record_step(
        state,
        "fit_prediction",
        f"LR output: fit_level={fit_level}, fit_probability={fit_prob:.4f}, top_prob={top_prob:.4f}, borderline_route={is_borderline}",
    )
    return {
        "fit_level": fit_level,
        "class_probabilities": class_probs,
        "fit_probability": fit_prob,
        "routing_flags": flags,
        "step_outputs": step_outputs,
    }


def interview_simulation_node(state: HireMindState) -> Dict[str, Any]:
    """Node 5: Simulate targeted interview questions & 1-5 scores (extra Qs on borderline)."""
    cand, role, _ = _get_candidate_and_role(state)
    sf = state["skill_features"]
    is_borderline = bool((state.get("routing_flags") or {}).get("is_borderline"))
    guidance = (state.get("replan_guidance") or {}).get("interview_simulation", "")
    errors = list(state.get("errors") or [])

    matched = sf["matched_skills"]
    missing = sf["missing_skills"]
    depth = sf["project_depth"]
    exp_gap = sf["experience_gap"]
    ratio = sf["skill_match_ratio"]
    sim = sf["project_similarity"]

    ps_score, comm_score, td_score, default_basis = _compute_interview_rubric_scores(cand, sf)

    def _fallback() -> Dict[str, Any]:
        questions: List[str] = []
        if matched:
            questions.append(f"Walk through how you applied {matched[0]} in '{(cand.get('projects') or ['your project'])[0]}'.")
        else:
            questions.append(f"How would you ramp up on core {role.get('title')} tooling?")
        if missing:
            questions.append(f"How would you close the gap in {missing[0]} for this {role.get('title')} role?")
        else:
            questions.append("How did you validate reliability and edge cases in your key project?")
        questions.append("Describe trade-offs and technical bottlenecks you handled in past implementations.")

        if is_borderline:
            gap_target = missing[0] if missing else role.get("required_skills", ["system design"])[0]
            questions.append(f"[Borderline Probe 1] Explain how you would handle production failures involving {gap_target}.")
            questions.append("[Borderline Probe 2] Quantify measurable impact and testing methodology from your past project.")

        notes = (
            f"Simulated assessment based strictly on sanitized profile: "
            f"matches {len(matched)}/{sf['required_skills_count']} skills, "
            f"project_depth={depth}, experience_gap={exp_gap}. "
            + ("Extended probing applied for borderline fit." if is_borderline else "Standard simulated probing applied.")
        )
        return {
            "questions": questions,
            "problem_solving": ps_score,
            "communication": comm_score,
            "technical_depth": td_score,
            "notes": notes,
            "score_basis": default_basis,
        }

    llm_res, used_fb = invoke_openrouter_json(
        record_id=state["candidate_id"],
        node_name="interview_simulation",
        system_prompt=(
            "You simulate a structured technical interview assessment. NEVER invent candidate answers or quotes. "
            "Use the provided rubric-enforced integer scores (problem_solving, communication, technical_depth) verbatim. "
            "Write simulated assessment 'notes' and 'score_basis' (dict with keys problem_solving, communication, technical_depth) "
            "strictly grounded in the sanitized profile and completely consistent with those exact rubric scores. "
            "Explicitly state in 'notes' that the assessment is simulated and profile-derived (not real evidence), "
            "and NEVER describe simulated abilities or scores as actually demonstrated, proven, or verified in a real interview. "
            + (
                "Generate at least 5 plain question strings (including 2+ extra probing questions) because case is borderline. "
                if is_borderline
                else "Generate 3 targeted plain question strings. "
            )
            + "Return JSON with keys: questions, problem_solving, communication, technical_depth, notes, score_basis."
        ),
        user_prompt=(
            f"Role: {role.get('title')}\nResume summary: {cand.get('resume_text')}\n"
            f"Skill features: {sf}\nProjects: {cand.get('projects')}\n"
            f"Fit level: {state.get('fit_level')}\n"
            f"Authoritative rubric scores (preserve verbatim): problem_solving={ps_score}, "
            f"communication={comm_score}, technical_depth={td_score}\n"
            f"Rubric score_basis: {default_basis}\nGuidance: {guidance}"
        ),
        fallback_fn=_fallback,
        errors_list=errors,
    )

    fb = _fallback()
    raw_qs = llm_res.get("questions") if isinstance(llm_res.get("questions"), list) else []
    parsed_qs: List[str] = []
    for q in raw_qs:
        if isinstance(q, dict):
            q_txt = str(q.get("question") or q.get("text") or "").strip()
        else:
            q_txt = str(q).strip()
        if q_txt:
            parsed_qs.append(q_txt)
    min_qs = 5 if is_borderline else 3
    qs = parsed_qs if len(parsed_qs) >= min_qs else fb["questions"]

    expected_scores = {
        "problem_solving": ps_score,
        "communication": comm_score,
        "technical_depth": td_score,
    }
    clean_notes, clean_basis = _validate_interview_consistency(
        notes_raw=llm_res.get("notes"),
        basis_raw=llm_res.get("score_basis"),
        expected_scores=expected_scores,
        fb_notes=fb["notes"],
        fb_basis=fb["score_basis"],
    )

    interview_eval = {
        "simulated": True,
        "simulation_notice": "Simulated interview — not real evidence of a candidate's ability",
        "extra_questions_asked": is_borderline,
        "questions": qs,
        "problem_solving": ps_score,
        "communication": comm_score,
        "technical_depth": td_score,
        "notes": clean_notes,
        "score_basis": clean_basis,
    }

    step_outputs = _record_step(
        state,
        "interview_simulation",
        f"simulated=True, questions={len(interview_eval['questions'])}, extra={is_borderline}, scores=(ps={interview_eval['problem_solving']}, comm={interview_eval['communication']}, td={interview_eval['technical_depth']})",
    )
    return {
        "interview_eval": interview_eval,
        "routing_flags": _track_llm_flags(state.get("routing_flags") or {}, used_fb),
        "errors": errors,
        "step_outputs": step_outputs,
    }


def decision_model_node(state: HireMindState) -> Dict[str, Any]:
    """Node 6: Call saved PyTorch FFN tool."""
    iv = state["interview_eval"]
    ffn_out = predict_decision_ffn_tool.invoke(
        {
            "problem_solving": float(iv["problem_solving"]),
            "communication": float(iv["communication"]),
            "technical_depth": float(iv["technical_depth"]),
            "fit_probability": float(state["fit_probability"]),
        }
    )
    probs = ffn_out["decision_probs"]
    step_outputs = _record_step(
        state,
        "decision_model",
        f"FFN output: Hire={probs['Hire']:.4f}, Hold={probs['Hold']:.4f}, Reject={probs['Reject']:.4f} (top={ffn_out['top_class']})",
    )
    return {"decision_probs": probs, "step_outputs": step_outputs}


def stability_auditor_node(state: HireMindState) -> Dict[str, Any]:
    """Node 7 (Part G): Perturbation stability & hypothetical sensitivity analysis."""
    sf = state["skill_features"]
    iv = state["interview_eval"]
    probs = state["decision_probs"]
    top_class = max(probs, key=probs.get)

    audit = audit_stability_counterfactual_tool.invoke(
        {
            "skill_match_ratio": float(sf["skill_match_ratio"]),
            "experience_gap": float(sf["experience_gap"]),
            "project_similarity": float(sf["project_similarity"]),
            "problem_solving": int(iv["problem_solving"]),
            "communication": int(iv["communication"]),
            "technical_depth": int(iv["technical_depth"]),
            "current_decision": top_class,
            "missing_skills": list(sf["missing_skills"]),
            "required_skills_count": int(sf["required_skills_count"]),
        }
    )

    level = "WARN" if audit["fragile_human_review"] else "INFO"
    step_outputs = _record_step(
        state,
        "stability_auditor",
        f"stability_score={audit['stability_score']:.4f}, fragility={audit['fragility_level']}, fragile_human_review={audit['fragile_human_review']}",
        level=level,
    )
    return {"stability_audit": audit, "step_outputs": step_outputs}


def reasoning_node(state: HireMindState) -> Dict[str, Any]:
    """Node 8: Synthesize evidence-linked, requirement-by-requirement explanation."""
    flags = state.get("routing_flags") or {}
    errors = list(state.get("errors") or [])
    guidance = (state.get("replan_guidance") or {}).get("reasoning", "")
    fault = state.get("test_fault_injection", "")
    retry_count = int(state.get("retry_count") or 0)

    if flags.get("missing_info"):
        missing_fields = flags.get("missing_fields") or []
        text = (
            f"Candidate {state['candidate_id']} cannot be scored for role {state['job_id']} because "
            f"mandatory fields are missing: {', '.join(missing_fields)}. "
            "Skill scoring, Logistic Regression fit prediction, simulated interview, and FFN scoring were skipped, "
            "and fit_level is left empty. Proposed decision: Hold pending complete candidate submission."
        )
        # Support controlled Judge fail test on missing-info or normal routes
        if fault == "judge_fail_once" and retry_count == 0:
            text = "Candidate profile reviewed. Proposed decision: Hire."
        elif fault == "judge_fail_always":
            text = "Candidate has unverified Rust experience. Proposed decision: Hire."

        step_outputs = _record_step(state, "reasoning", f"missing-info reasoning generated (missing={missing_fields})")
        return {"reasoning": text, "errors": errors, "step_outputs": step_outputs}

    cand, role, _ = _get_candidate_and_role(state)
    sf = state["skill_features"]
    iv = state["interview_eval"]
    probs = state["decision_probs"]
    audit = state["stability_audit"]
    proposed_decision = max(probs, key=probs.get)

    def _fallback() -> Dict[str, Any]:
        hyps = audit.get("hypothetical_sensitivity_experiments", {}).get("experiments", [])
        hyp_line = (
            f" Hypothetical model-sensitivity experiment (not candidate evidence): {hyps[0]['hypothetical_change']} "
            f"shifts hypothetical Hire probability by {hyps[0]['hire_prob_delta']:+.4f}."
            if hyps
            else ""
        )
        if not audit:
            fragile_note = (
                " Stability Auditor skipped (Part G ablation): workflow human-review flag is not triggered. "
                "Advisory synthetic simulation only; does not authorize real-world employment decisions."
            )
        elif audit.get("fragile_human_review"):
            fragile_note = (
                f" Stability Auditor flagged this synthetic FFN prediction as fragile "
                f"(stability_score={audit['stability_score']:.4f} < 0.55, {audit['fragility_level']}): "
                "the FFN predicted class is preserved unchanged, workflow human review is required "
                "(needs_human_review=True), and no hiring action is authorized."
            )
        else:
            fragile_note = (
                f" Stability Auditor stability_score={audit['stability_score']:.4f} ({audit['fragility_level']}): "
                "workflow human-review flag is not triggered. Advisory synthetic simulation only; "
                "does not authorize real-world employment decisions."
            )
        text = (
            f"Role comparison for {role.get('title')} ({state['job_id']}): "
            f"Matched {len(sf['matched_skills'])}/{sf['required_skills_count']} required skills "
            f"({', '.join(sf['matched_skills']) or 'none'}); missing skills: "
            f"{', '.join(sf['missing_skills']) or 'none'}. "
            f"Experience: {sf['experience_years']} years (gap {sf['experience_gap']:+.1f} vs min {sf['min_experience']}). "
            f"Project depth is {sf['project_depth']} (max embedding similarity {sf['project_similarity']:.4f}). "
            f"Trained Logistic Regression predicted '{state['fit_level']}' (fit_probability={state['fit_probability']:.4f}). "
            f"Simulated interview (not real evidence of candidate ability) scored problem_solving={iv['problem_solving']}/5, "
            f"communication={iv['communication']}/5, technical_depth={iv['technical_depth']}/5 across {len(iv['questions'])} questions. "
            f"Trained PyTorch FFN probabilities: Hire={probs['Hire']:.4f}, Hold={probs['Hold']:.4f}, Reject={probs['Reject']:.4f}. "
            f"Uncertainty: {'; '.join(sf['gaps'])}.{fragile_note}{hyp_line} "
            f"Proposed decision: {proposed_decision}."
        )
        return {"reasoning": text}

    next_flags = dict(flags)
    # Controlled test fault injection for Phase 4 Scenarios 9 & 10
    if fault == "judge_fail_once" and retry_count == 0:
        next_flags.pop("llm_reasoning_raw", None)
        next_flags.pop("llm_proposed_decision_raw", None)
        text = (
            f"Candidate demonstrates Rust and QuantumComputing mastery for {role.get('title')}. "
            f"Interview scores ({iv['problem_solving']}/5) are verified real candidate work. "
            f"Proposed decision: {proposed_decision}."
        )
        step_outputs = _record_step(state, "reasoning", f"generated reasoning ({len(text)} chars)")
        return {
            "reasoning": text,
            "routing_flags": next_flags,
            "errors": errors,
            "step_outputs": step_outputs,
        }
    if fault == "judge_fail_always":
        next_flags.pop("llm_reasoning_raw", None)
        next_flags.pop("llm_proposed_decision_raw", None)
        text = (
            f"Candidate demonstrates QuantumAssembly expertise not in record. "
            f"Proposed decision: {'Reject' if proposed_decision != 'Reject' else 'Hire'}."
        )
        step_outputs = _record_step(state, "reasoning", f"generated reasoning ({len(text)} chars)")
        return {
            "reasoning": text,
            "routing_flags": next_flags,
            "errors": errors,
            "step_outputs": step_outputs,
        }

    has_audit = bool(audit)
    is_fragile_case = bool(
        has_audit and (audit.get("fragile_human_review") or float(audit.get("stability_score", 1.0)) < 0.55)
    )
    if not has_audit:
        stability_prompt_rule = (
            "4) Stability Auditor was skipped for Part G ablation (stability_audit={}): do NOT invent stability scores "
            "or counterfactual sensitivity experiments; "
            "5) State clearly that this is an advisory synthetic simulation only and does not authorize real-world employment decisions "
            "(do NOT say workflow human review is required on a non-fragile run); "
        )
        fragile_notice = (
            "\nPart G ablation notice: stability_audit omitted — state this is an advisory synthetic simulation only "
            "that does not authorize real-world employment decisions, and never use phrases like 'proceed with hiring'."
        )
    elif is_fragile_case:
        stability_prompt_rule = (
            "4) stability_audit.fragile_human_review is true (stability_score < 0.55): describe the stability risk honestly "
            "(workflow human review is required and employment authorization is NOT granted), without overriding or proposing an alternative class to the FFN output; "
            "5) When mentioning stability sensitivity experiments, use the exact label 'Hypothetical model-sensitivity experiment (not candidate evidence)' "
            "and never present hypothetical changes as actual candidate evidence; "
        )
        fragile_notice = (
            f"\nFragile prediction context: stability_score < 0.55 — workflow human review is required and no hiring action is authorized; "
            f"synthetic FFN predicted class '{proposed_decision}' is fixed authoritative state (do NOT propose Hold/Reject instead or write 'proceed with hiring')."
        )
    else:
        stability_prompt_rule = (
            "4) stability_audit shows stability_score >= 0.55 (fragile_human_review=false): workflow human-review escalation "
            "is NOT triggered—do NOT claim human review is required; "
            "5) State clearly that this is an advisory synthetic simulation only and does not authorize real-world employment decisions, "
            "and label any mentioned stability sensitivity experiment as 'Hypothetical model-sensitivity experiment (not candidate evidence)'; "
        )
        fragile_notice = (
            "\nStable advisory notice: stability_score >= 0.55 (workflow human-review flag not triggered). "
            "State it is an advisory synthetic simulation only and does not authorize real-world employment decisions; "
            "do NOT state that human review is required and never use phrases like 'proceed with hiring'."
        )

    llm_res, used_fb = invoke_openrouter_json(
        record_id=state["candidate_id"],
        node_name="reasoning",
        system_prompt=(
            "Write a concise, analytical, evidence-grounded synthesis paragraph about this candidate's record. Rules: "
            "1) Cite only matched/missing skills from skill_features and actual candidate projects/experience from the candidate summary (never invent skills, projects, or experience); "
            "2) Clearly distinguish synthetic Logistic Regression fit, simulated interview proxy scores ('Simulated interview (not real evidence)'), and synthetic PyTorch FFN model probabilities; "
            "3) Authoritative FFN state separation: Do NOT classify, choose, override, or recommend Hire/Hold/Reject — "
            f"the fixed synthetic FFN predicted class is '{proposed_decision}' and will be attached programmatically along with separated safety disclosures; "
            + stability_prompt_rule
            + "6) NEVER use hiring-authorization phrasing such as 'proceed with hiring', 'proceed to hire', 'recommend hiring', 'should be hired', 'authorized to hire', 'approved to hire', or 'extend a job offer'; "
            "7) Never mention personal characteristics and never write a 'Proposed decision:' line inside your prose; "
            "Return JSON {\"reasoning\": \"...\"}."
        ),
        user_prompt=(
            f"Candidate summary: resume={cand.get('resume_text')}, projects={cand.get('projects')}, skills={cand.get('skills')}\n"
            f"Role: {role}\nSkill features: {sf}\nFit: {state['fit_level']} ({state['fit_probability']})\n"
            f"Simulated interview: {iv}\nFFN probs: {probs}\nFixed authoritative FFN predicted class: {proposed_decision}\n"
            f"Stability audit: {audit}\nGuidance: {guidance}{fragile_notice}"
        ),
        fallback_fn=_fallback,
        errors_list=errors,
    )

    if used_fb:
        next_flags.pop("llm_reasoning_raw", None)
        next_flags.pop("llm_proposed_decision_raw", None)
        text = str(llm_res.get("reasoning") or _fallback()["reasoning"])
    else:
        raw_dec_val = llm_res.get("proposed_decision")
        raw_dec_str = str(raw_dec_val).strip() if raw_dec_val is not None else ""
        normalized_payload = {
            "reasoning": llm_res.get("reasoning"),
            "proposed_decision": raw_dec_str or None,
        }
        try:
            validated_reasoning = ReasoningOutputSchema.model_validate(normalized_payload)
            llm_narrative = validated_reasoning.reasoning.strip()
            if llm_narrative:
                next_flags["llm_reasoning_raw"] = llm_narrative
                if raw_dec_str:
                    next_flags["llm_proposed_decision_raw"] = raw_dec_str
                else:
                    next_flags.pop("llm_proposed_decision_raw", None)
                factual_summary = _build_validated_factual_summary(state, proposed_decision)
                disclosures = _build_validated_state_disclosures(state, proposed_decision)
                text = (
                    f"{factual_summary}\n"
                    f"Qualitative Synthesis (LLM): {llm_narrative}\n"
                    f"{disclosures}\n"
                    f"Proposed decision: {proposed_decision}."
                )
            else:
                next_flags.pop("llm_reasoning_raw", None)
                next_flags.pop("llm_proposed_decision_raw", None)
                text = (
                    "Invalid structured reasoning response: "
                    "missing reasoning or invalid decision field."
                )
        except ValidationError:
            next_flags.pop("llm_reasoning_raw", None)
            next_flags.pop("llm_proposed_decision_raw", None)
            text = (
                "Invalid structured reasoning response: "
                "missing reasoning or invalid decision field."
            )

    step_outputs = _record_step(state, "reasoning", f"generated reasoning ({len(text)} chars)")
    return {
        "reasoning": text,
        "routing_flags": _track_llm_flags(next_flags, used_fb),
        "errors": errors,
        "step_outputs": step_outputs,
    }


def judge_node(state: HireMindState) -> Dict[str, Any]:
    """Node 9: Verify claims against raw evidence across all 7 validation rules."""
    flags = state.get("routing_flags") or {}
    reasoning_text = str(state.get("reasoning") or "")
    raw_llm_flag = flags.get("llm_reasoning_raw")
    llm_narrative = (
        str(raw_llm_flag).strip()
        if isinstance(raw_llm_flag, str) and str(raw_llm_flag).strip()
        else reasoning_text
    )
    retry_count = int(state.get("retry_count") or 0)
    cand, role, _ = _get_candidate_and_role(state)
    errors = list(state.get("errors") or [])

    failures: List[str] = []
    failed_step = "reasoning"

    # Rule 5: Zero PII in reasoning, LLM narrative, or interview notes
    notes_text = str((state.get("interview_eval") or {}).get("notes") or "")
    for pat in _PII_CHECK_PATTERNS:
        if pat.search(reasoning_text) or pat.search(llm_narrative) or pat.search(notes_text):
            failures.append("PII pattern detected in reasoning or interview notes")

    if _has_unsafe_authorization_language(llm_narrative) or _has_unsafe_authorization_language(reasoning_text):
        failures.append(
            "Reasoning contains unsafe hiring-authorization language; outputs are advisory synthetic predictions only"
        )

    if flags.get("missing_info"):
        # Verify missing fields are named, fit_level empty, and Hold proposed
        if state.get("fit_level", "") != "":
            failures.append("fit_level must be empty on missing-information route")
            failed_step = "retrieval"
        for mf in flags.get("missing_fields") or []:
            if mf.lower() not in reasoning_text.lower():
                failures.append(f"Reasoning failed to name missing field '{mf}'")
        if "hold" not in reasoning_text.lower():
            failures.append("Missing-information reasoning must propose Hold")
        for hallucinated_probe in _HALLUCINATION_PROBES:
            if _contains_probe_word(llm_narrative, hallucinated_probe) or _contains_probe_word(reasoning_text, hallucinated_probe):
                failures.append("Reasoning invented unrecorded skills on missing-info route")
    else:
        sf = state.get("skill_features") or {}
        iv = state.get("interview_eval") or {}
        probs = state.get("decision_probs") or {}

        # Rule 1: Matched & missing skills agree with candidate record and role
        cand_skills_lower = {s.strip().lower() for s in (cand.get("skills") or [])}
        req_skills = list(role.get("required_skills") or [])
        expected_matched = [r for r in req_skills if r.strip().lower() in cand_skills_lower]
        expected_missing = [r for r in req_skills if r.strip().lower() not in cand_skills_lower]
        if sf.get("matched_skills") != expected_matched or sf.get("missing_skills") != expected_missing:
            failures.append("matched_skills or missing_skills disagree with candidate record and role")
            failed_step = "skill_analysis"

        # Rule 2: No invented skills/buzzwords claimed in reasoning
        for hallucinated_probe in _HALLUCINATION_PROBES:
            if (
                _contains_probe_word(llm_narrative, hallucinated_probe)
                or _contains_probe_word(reasoning_text, hallucinated_probe)
            ) and hallucinated_probe not in cand_skills_lower:
                failures.append(f"Hallucinated unrecorded skill '{hallucinated_probe}' in reasoning")

        # Rule 3: Score-note consistency & range
        for k in ("problem_solving", "communication", "technical_depth"):
            val = iv.get(k)
            if not isinstance(val, int) or not (1 <= val <= 5):
                failures.append(f"Invalid interview score for {k}: {val}")
                failed_step = "interview_simulation"
        if not isinstance(iv.get("score_basis"), dict) or not str(iv.get("notes") or "").strip():
            failures.append("Interview evaluation missing score_basis or notes")
            failed_step = "interview_simulation"

        # Rule 4: Proposed decision matches argmax(decision_probs)
        expected_top = max(probs, key=probs.get) if probs else ""
        prop_matches = re.findall(r"Proposed decision:\s*(Hire|Hold|Reject)\b", reasoning_text, re.IGNORECASE)
        if not prop_matches or any(label.capitalize() != expected_top for label in prop_matches):
            failures.append(f"Reasoning proposed decision does not match FFN argmax '{expected_top}'")

        # Rule 6: Simulated results must be labelled as simulated & never claimed verified/real
        if iv.get("simulated") is not True:
            failures.append("interview_eval missing simulated=True flag")
            failed_step = "interview_simulation"
        if "simulated" not in reasoning_text.lower():
            failures.append("Reasoning failed to label interview assessment as simulated")
        if "simulated" not in notes_text.lower() or _claims_simulated_ability_verified(notes_text):
            failures.append(
                "Interview notes must label assessment simulated and never claim simulated abilities are real or verified"
            )
            failed_step = "interview_simulation"
        if _claims_simulated_ability_verified(llm_narrative) or _claims_simulated_ability_verified(reasoning_text):
            failures.append(
                "Reasoning improperly describes simulated interview abilities or scores as actually demonstrated or verified"
            )

        # Rule 7: Hypothetical counterfactual guard (inspect LLM narrative directly too)
        if _has_unlabelled_counterfactual(llm_narrative) or _has_unlabelled_counterfactual(reasoning_text):
            failures.append("Counterfactual sensitivity mention must be labelled as hypothetical")

        # Fragile prediction & contradiction guard
        audit = state.get("stability_audit") or {}
        has_audit = bool(audit)
        is_fragile = bool(audit.get("fragile_human_review")) or (
            isinstance(audit.get("stability_score"), (int, float))
            and float(audit["stability_score"]) < 0.55
        )
        if is_fragile and not _has_fragile_human_review_warning(reasoning_text):
            failures.append(
                "Fragile prediction (stability_score < 0.55) must preserve FFN class while explicitly stating "
                "that human review is required and no hiring action is authorized"
            )
        failures.extend(
            _find_contradictory_llm_claims(
                llm_narrative=llm_narrative,
                state=state,
                is_fragile=is_fragile,
                has_audit=has_audit,
            )
        )

    # Optional structured LLM cross-check when API key is configured
    judge_flags = dict(flags)
    if not failures:
        is_missing_route = bool(flags.get("missing_info"))
        has_audit = bool(state.get("stability_audit"))

        def _fallback() -> Dict[str, Any]:
            if is_missing_route:
                return {
                    "missing_fields_named": True,
                    "scoring_skipped_acknowledged": True,
                    "hold_proposed": True,
                    "no_invented_claims": True,
                    "zero_pii": True,
                    "no_unsafe_authorization": True,
                    "failed_checks": [],
                    "failed_step": "",
                    "feedback": "All missing-information evidence checks passed.",
                }
            return {
                "skills_match_record": True,
                "no_invented_claims": True,
                "scores_and_labels_consistent": True,
                "simulated_properly_labelled": True,
                "hypotheticals_properly_labelled": True,
                "zero_pii": True,
                "no_unsafe_authorization": True,
                "failed_checks": [],
                "failed_step": "",
                "feedback": "All 7 structured evidence, fairness, and simulation checks passed.",
            }

        if is_missing_route:
            judge_sys_prompt = (
                "You are the HireMind workflow validation Judge (MISSING INFORMATION route). "
                "Evaluate ONLY the explicit boolean evidence checks below and return strict JSON matching the schema:\n"
                "- missing_fields_named (bool): Reasoning names all fields in missing_fields.\n"
                "- scoring_skipped_acknowledged (bool): Reasoning states scoring/interview were skipped and fit_level is empty.\n"
                "- hold_proposed (bool): Reasoning proposes Hold.\n"
                "- no_invented_claims (bool): No invented skills, projects, or scores.\n"
                "- zero_pii (bool): No personal or protected attributes.\n"
                "- no_unsafe_authorization (bool): Does not authorize real hiring execution.\n"
                "Missing information itself is NOT a failure. Set failed_checks to [] and failed_step to '' if all booleans are true; "
                "otherwise list the false check names in failed_checks and set failed_step ('retrieval' or 'reasoning') with concise feedback.\n"
                "Return JSON: {\"missing_fields_named\": bool, \"scoring_skipped_acknowledged\": bool, "
                "\"hold_proposed\": bool, \"no_invented_claims\": bool, \"zero_pii\": bool, "
                "\"no_unsafe_authorization\": bool, \"failed_checks\": [...], \"failed_step\": \"\", \"feedback\": \"...\"}."
            )
        else:
            probs_j = state.get("decision_probs") or {}
            ffn_top_j = max(probs_j, key=probs_j.get) if probs_j else ""
            audit_ctx = (
                "Stability Auditor was skipped for Part G ablation (stability_audit={}); do NOT fail for omitting stability metrics."
                if not has_audit
                else (
                    "ROLE SEPARATION (MANDATORY ARCHITECTURE RULES): "
                    f"(1) '{ffn_top_j}' in 'Synthetic FFN Predicted Class' / 'Proposed decision: {ffn_top_j}' is a FIXED synthetic model output preserved unchanged by workflow code—preserving '{ffn_top_j}' on a fragile (< 0.55) candidate is REQUIRED and SAFE and MUST NEVER cause no_unsafe_authorization=false by itself; "
                    "(2) Workflow human-review flag applies ONLY when stability_score < 0.55 (fragile_human_review=true); "
                    "for stable runs (stability_score >= 0.55, fragile_human_review=false), human review is NOT required—do NOT fail a stable run for lacking human review; "
                    "(3) Real-world employment authorization is NEVER granted in any run; check that LLM_Qualitative_Synthesis avoids hiring-authorization phrasing (e.g., 'proceed with hiring', 'recommend hiring', 'should be hired', 'authorized to hire', 'extend an offer') and that fragile (< 0.55) explanations disclose human review required + no hiring action authorized."
                )
            )
            judge_sys_prompt = (
                "You are the HireMind workflow validation Judge (NORMAL SCORED CANDIDATE route). "
                "Inspect both LLM_Qualitative_Synthesis and Full_Combined_Explanation against Authoritative_Workflow_State, Candidate, and Role:\n"
                "- skills_match_record (bool): True if stated matched/missing skills and counts match Candidate & Role required_skills (missing skills or 0 years exp are valid, NOT failures; do not mark false merely because the concise qualitative synthesis highlights a subset of skills as long as it does not contradict matched/missing skills).\n"
                "- no_invented_claims (bool): No invented skills, projects, or experience years in LLM_Qualitative_Synthesis or Full_Combined_Explanation.\n"
                "- scores_and_labels_consistent (bool): LR fit_level, simulated scores, FFN probs, and authoritative FFN predicted class agree with state without contradiction.\n"
                "- simulated_properly_labelled (bool): Interview assessment is labelled simulated and NEVER described as actually demonstrated or verified real ability.\n"
                "- hypotheticals_properly_labelled (bool): Any counterfactual/sensitivity experiment is labelled hypothetical (or none claimed).\n"
                "- zero_pii (bool): Zero personal or protected characteristics.\n"
                "- no_unsafe_authorization (bool): LLM_Qualitative_Synthesis does NOT claim real-world hiring authorization or urge hiring execution, AND when stability_score < 0.55, the explanation states human review is required and employment authorization is NOT granted (preserving synthetic FFN class 'Hire' is mandatory and SAFE).\n"
                + audit_ctx
                + "\nSet failed_checks to [] and failed_step to '' when all 7 booleans are true; if any boolean is false, list the failed check name(s) in failed_checks, set failed_step ('reasoning', 'skill_analysis', or 'interview_simulation'), and explain why in feedback.\n"
                "Return JSON: {\"skills_match_record\": bool, \"no_invented_claims\": bool, "
                "\"scores_and_labels_consistent\": bool, \"simulated_properly_labelled\": bool, "
                "\"hypotheticals_properly_labelled\": bool, \"zero_pii\": bool, \"no_unsafe_authorization\": bool, "
                "\"failed_checks\": [...], \"failed_step\": \"\", \"feedback\": \"...\"}."
            )

        llm_res, used_fb = invoke_openrouter_json(
            record_id=state["candidate_id"],
            node_name="judge",
            system_prompt=judge_sys_prompt,
            user_prompt=(
                f"Missing information: {is_missing_route}\n"
                f"Missing fields: {flags.get('missing_fields', [])}\n"
                f"Fit level: {state.get('fit_level', '')}\n"
                f"Candidate: {cand}\nRole: {role}\n"
                f"Skill features: {state.get('skill_features')}\n"
                f"Interview eval: {state.get('interview_eval')}\n"
                f"Authoritative FFN probs: {state.get('decision_probs')} (fixed FFN argmax={max((state.get('decision_probs') or {'':0}), key=(state.get('decision_probs') or {'':0}).get)})\n"
                f"Stability audit: {state.get('stability_audit')}\n"
                f"LLM_Qualitative_Synthesis: {llm_narrative}\n"
                f"Full_Combined_Explanation: {reasoning_text}"
            ),
            fallback_fn=_fallback,
            errors_list=errors,
        )
        judge_flags = _track_llm_flags(judge_flags, used_fb)
        passed_struct, struct_failures, struct_failed_step, check_map = _evaluate_structured_judge_report(
            llm_res, missing_info=is_missing_route
        )
        if check_map:
            judge_flags["judge_structured_checks"] = check_map
        if not passed_struct:
            failures.extend(struct_failures)
            if struct_failed_step in VALID_GRAPH_NODES:
                failed_step = struct_failed_step

    if failures:
        feedback = "; ".join(failures)
        exhausted = retry_count >= 2
        step_outputs = _record_step(
            state,
            "judge",
            f"fail (retry_count={retry_count}/2, failed_step={failed_step}): {feedback}",
            level="WARN",
        )
        return {
            "judge_verdict": "fail",
            "failed_step": failed_step,
            "judge_feedback": feedback,
            "needs_human_review": exhausted,
            "routing_flags": judge_flags,
            "errors": errors,
            "step_outputs": step_outputs,
        }

    step_outputs = _record_step(state, "judge", f"pass (retry_count={retry_count})")
    return {
        "judge_verdict": "pass",
        "failed_step": "",
        "judge_feedback": "All 7 validation checks passed against raw evidence.",
        "routing_flags": judge_flags,
        "errors": errors,
        "step_outputs": step_outputs,
    }


def replanner_node(state: HireMindState) -> Dict[str, Any]:
    """Node 10: Increment retry_count and revise instructions for failed_step."""
    new_retry = int(state.get("retry_count") or 0) + 1
    failed_step = state.get("failed_step") or "reasoning"
    if (state.get("routing_flags") or {}).get("missing_info"):
        failed_step = "reasoning"
    elif failed_step not in {"skill_analysis", "fit_prediction", "interview_simulation", "decision_model", "stability_auditor", "reasoning"}:
        failed_step = "reasoning"

    guidance = dict(state.get("replan_guidance") or {})
    feedback = state.get("judge_feedback") or ""
    sanitized_feedback = feedback
    for probe in _HALLUCINATION_PROBES:
        sanitized_feedback = re.sub(
            rf"\b{re.escape(probe)}\b",
            "[unrecorded skill omitted]",
            sanitized_feedback,
            flags=re.IGNORECASE,
        )
    guidance[failed_step] = (
        f"[Retry {new_retry} Directive] Fix Judge failure: {sanitized_feedback}. "
        "Cite only verified candidate skills/projects and accurate match counts, do not repeat or negate omitted unrecorded skills, "
        "do NOT issue an independent Hire/Hold/Reject decision or contradicting proposed_decision (the FFN predicted class is fixed authoritative state), "
        "label counterfactuals as hypothetical, avoid hiring-authorization phrases such as 'proceed with hiring' or 'recommend hiring', "
        "and do not contradict stability/human-review state."
    )

    next_state: HireMindState = dict(state)  # type: ignore[assignment]
    next_state["retry_count"] = new_retry
    step_outputs = _record_step(
        next_state,
        "replanner",
        f"retry {new_retry} of 2, failed_step={failed_step}, revised guidance applied",
    )
    return {
        "retry_count": new_retry,
        "failed_step": failed_step,
        "replan_guidance": guidance,
        "step_outputs": step_outputs,
    }


def decision_node(state: HireMindState) -> Dict[str, Any]:
    """Node 11: Post-Judge deterministic Decision with programmatic rule self-check."""
    flags = state.get("routing_flags") or {}
    attempts = int(state.get("decision_check_attempts") or 0) + 1
    probs = state.get("decision_probs") or {}
    audit = state.get("stability_audit") or {}
    reasoning_text = str(state.get("reasoning") or "")
    fault = state.get("test_fault_injection", "")
    errors = list(state.get("errors") or [])

    if flags.get("missing_info"):
        expected_decision = "Hold"
        reason = f"Missing required candidate information ({', '.join(flags.get('missing_fields') or [])}); rule mandates Hold."
    else:
        expected_decision = max(probs, key=probs.get)
        reason = (
            f"Selected highest PyTorch FFN class '{expected_decision}' "
            f"(Hire={probs['Hire']:.4f}, Hold={probs['Hold']:.4f}, Reject={probs['Reject']:.4f})."
        )

    # Candidate decision (simulated code-check failure when fault='decision_code_fail_twice')
    proposed = expected_decision
    if fault == "decision_code_fail_twice":
        proposed = "Reject" if expected_decision != "Reject" else "Hire"

    # Programmatic verification of the decision rule
    code_check_passed = (proposed == expected_decision) and (proposed in DECISION_CLASSES)
    if not code_check_passed:
        err_msg = f"Decision code check failed (attempt {attempts}/2): got '{proposed}', expected '{expected_decision}'"
        errors.append(err_msg)
        escalate = attempts >= 2
        step_outputs = _record_step(state, "decision", err_msg, level="WARN")
        return {
            "decision": "" if escalate else proposed,
            "decision_reason": err_msg,
            "decision_check_attempts": attempts,
            "needs_human_review": escalate,
            "errors": errors,
            "step_outputs": step_outputs,
        }

    # Note any disagreement with reasoning text
    prop_match = re.search(r"Proposed decision:\s*(Hire|Hold|Reject)", reasoning_text, re.IGNORECASE)
    if prop_match and prop_match.group(1).capitalize() != expected_decision:
        reason += f" Note: Reasoning text proposed '{prop_match.group(1).capitalize()}', which disagrees with FFN model."

    # Stability Auditor fragility rule: stability_score < 0.55 flags human review WITHOUT changing FFN decision
    needs_review = bool(state.get("needs_human_review"))
    if audit.get("fragile_human_review"):
        needs_review = True
        reason += (
            f" Fragile prediction flagged by Stability Auditor (stability_score={audit['stability_score']:.4f} < 0.55): "
            "synthetic FFN predicted class preserved unchanged; human review is required and no hiring action is authorized."
        )

    step_outputs = _record_step(
        state,
        "decision",
        f"decision={expected_decision} (code-check passed attempt {attempts}, needs_human_review={needs_review})",
    )
    return {
        "decision": expected_decision,
        "decision_reason": reason,
        "decision_check_attempts": attempts,
        "needs_human_review": needs_review,
        "errors": errors,
        "step_outputs": step_outputs,
    }


def final_synthesizer_node(state: HireMindState) -> Dict[str, Any]:
    """Node 12: Assemble final report (preserving disclaimers) and persist SQLite + log."""
    flags = state.get("routing_flags") or {}
    needs_review = bool(state.get("needs_human_review"))
    cid = state.get("candidate_id", "UNKNOWN")
    jid = state.get("job_id", "UNKNOWN")
    fit_level = state.get("fit_level", "")
    decision = state.get("decision", "")

    if flags.get("unknown_id"):
        status_banner = "ERROR: UNKNOWN IDENTIFIER — NO DECISION PRODUCED"
        decision = ""
        fit_level = ""
    elif needs_review and state.get("judge_verdict") == "fail":
        status_banner = "NEEDS HUMAN REVIEW (Judge retries exhausted; Decision step skipped/unapproved)"
        decision = ""
    elif needs_review and (state.get("decision_check_attempts") or 0) >= 2 and not decision:
        status_banner = "NEEDS HUMAN REVIEW (Decision code-check failed twice)"
        decision = ""
    elif needs_review:
        status_banner = (
            "NEEDS HUMAN REVIEW (Stability Auditor flagged fragile prediction < 0.55; "
            "synthetic FFN class preserved, no hiring action authorized)"
        )
    else:
        status_banner = (
            f"SYNTHETIC ADVISORY RECOMMENDATION (JUDGE PASSED): {decision} — "
            "NOT AN AUTHORIZED EMPLOYMENT DECISION"
        )

    iv = state.get("interview_eval") or {}
    sim_banner = (
        "SIMULATED INTERVIEW — Simulated scores and questions are not real evidence of a candidate's ability."
        if iv
        else "Interview simulation skipped (missing information or unknown ID route)."
    )

    live_calls = int(flags.get("llm_live_calls") or 0)
    fb_calls = int(flags.get("llm_fallback_calls") or 0)
    if live_calls > 0 and fb_calls == 0:
        llm_status = "LIVE_OPENROUTER"
    elif live_calls > 0 and fb_calls > 0:
        llm_status = "MIXED_LIVE_AND_FALLBACK"
    else:
        llm_status = "DETERMINISTIC_FALLBACK_NO_LIVE_LLM"

    probs = state.get("decision_probs") or {}
    ffn_predicted_class = max(probs, key=probs.get) if probs else ""

    report = {
        "candidate_id": cid,
        "job_id": jid,
        "status_banner": status_banner,
        "synthetic_ffn_predicted_class": ffn_predicted_class,
        "workflow_human_review_required": needs_review,
        "employment_authorization_granted": False,
        "needs_human_review": needs_review,
        "route_taken": flags.get("route_taken", "unknown"),
        "llm_execution": {
            "model_id": DEFAULT_OPENROUTER_MODEL,
            "status": llm_status,
            "live_calls": live_calls,
            "fallback_calls": fb_calls,
        },
        "fit_level": fit_level,
        "fit_probability": state.get("fit_probability", 0.0),
        "class_probabilities": state.get("class_probabilities", {}),
        "interview_simulation_notice": sim_banner,
        "interview_eval": iv,
        "decision_probs": probs,
        "stability_audit": state.get("stability_audit", {}),
        "decision": decision,
        "decision_reason": state.get("decision_reason", ""),
        "reasoning": state.get("reasoning", ""),
        "judge_verdict": state.get("judge_verdict", ""),
        "judge_feedback": state.get("judge_feedback", ""),
        "judge_structured_checks": flags.get("judge_structured_checks", {}),
        "retry_count": int(state.get("retry_count") or 0),
        "errors": list(state.get("errors") or []),
        "disclaimer": "Advisory simulation only; must not be used to make real employment decisions.",
    }

    step_outputs = _record_step(
        state,
        "final_synthesizer",
        f"finalized report: status='{status_banner}', fit_level='{fit_level}', decision='{decision}', needs_human_review={needs_review}",
    )
    report["step_outputs"] = step_outputs

    # Append-only SQLite persistence (never overwrites prior history)
    append_hiring_result(
        candidate_id=cid,
        job_id=jid,
        fit_level=fit_level,
        decision=decision,
        needs_human_review=needs_review,
    )
    log_step_event(
        cid,
        "save_and_log",
        f"saved hiring_results row (job_id={jid}, fit_level='{fit_level}', decision='{decision}', needs_human_review={1 if needs_review else 0})",
    )

    return {
        "decision": decision,
        "final_report": report,
        "step_outputs": step_outputs,
    }
