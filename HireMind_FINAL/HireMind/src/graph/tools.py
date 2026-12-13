"""LangChain tools for retrieval, similarity, and Part G Stability Auditor."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import CANDIDATES_FILE, DECISION_CLASSES, JOB_ROLES_FILE
from src.embeddings import (
    compute_max_project_similarity,
    query_similar_candidates,
    sanitize_candidate_record,
)
from src.models.model_tools import _load_ffn_artifacts, _load_lr_artifacts


class RetrieveRecordInput(BaseModel):
    candidate_id: str
    job_id: str
    custom_candidate: Optional[Dict[str, Any]] = None


class SimilarCandidatesInput(BaseModel):
    query_text: str
    top_k: int = Field(default=3, ge=1, le=10)
    exclude_candidate_id: Optional[str] = None


class ProjectSimilarityInput(BaseModel):
    candidate_projects: List[str]
    preferred_projects: List[str]


class StabilityAuditInput(BaseModel):
    skill_match_ratio: float = Field(..., ge=0.0, le=1.0)
    experience_gap: float
    project_similarity: float = Field(..., ge=-1.0, le=1.0)
    problem_solving: int = Field(..., ge=1, le=5)
    communication: int = Field(..., ge=1, le=5)
    technical_depth: int = Field(..., ge=1, le=5)
    current_decision: str
    missing_skills: List[str] = Field(default_factory=list)
    required_skills_count: int = Field(default=5, ge=1)


@tool("retrieve_candidate_and_role_tool", args_schema=RetrieveRecordInput)
def retrieve_candidate_and_role_tool(
    candidate_id: str,
    job_id: str,
    custom_candidate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fetch candidate & job role records, strip PII, and detect unknown IDs or missing fields."""
    candidates: List[Dict[str, Any]] = json.loads(
        CANDIDATES_FILE.read_text(encoding="utf-8")
    )
    roles: List[Dict[str, Any]] = json.loads(
        JOB_ROLES_FILE.read_text(encoding="utf-8")
    )

    cand = custom_candidate or next(
        (c for c in candidates if c["candidate_id"] == candidate_id), None
    )
    role = next((r for r in roles if r["role_id"] == job_id), None)

    unknown_reasons: List[str] = []
    if cand is None:
        unknown_reasons.append(f"Unknown candidate_id '{candidate_id}'")
    if role is None:
        unknown_reasons.append(f"Unknown job_id '{job_id}'")

    if unknown_reasons:
        return {
            "found": False,
            "unknown_reasons": unknown_reasons,
            "candidate": None,
            "role": role,
            "missing_fields": [],
            "pii_stripped": True,
        }

    sanitized = sanitize_candidate_record(cand)
    missing_fields: List[str] = []
    if not str(sanitized.get("resume_text") or "").strip():
        missing_fields.append("resume_text")
    skills_val = sanitized.get("skills")
    if not isinstance(skills_val, list) or len(skills_val) == 0:
        missing_fields.append("skills")
    # 0 years is explicitly VALID; only None/null is missing
    if sanitized.get("experience_years") is None:
        missing_fields.append("experience_years")

    return {
        "found": True,
        "unknown_reasons": [],
        "candidate": sanitized,
        "role": role,
        "missing_fields": missing_fields,
        "pii_stripped": True,
    }


@tool("retrieve_similar_candidates_tool", args_schema=SimilarCandidatesInput)
def retrieve_similar_candidates_tool(
    query_text: str,
    top_k: int = 3,
    exclude_candidate_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve top-k similar past training candidates from the train-only FAISS index."""
    if not query_text.strip():
        return []
    return query_similar_candidates(
        query_text=query_text,
        top_k=top_k,
        exclude_candidate_id=exclude_candidate_id,
    )


@tool("compute_project_similarity_tool", args_schema=ProjectSimilarityInput)
def compute_project_similarity_tool(
    candidate_projects: List[str],
    preferred_projects: List[str],
) -> Dict[str, Any]:
    """Compute highest cosine similarity between candidate projects and preferred role projects."""
    score, best_pair = compute_max_project_similarity(
        candidate_projects=candidate_projects,
        preferred_projects=preferred_projects,
    )
    return {
        "max_similarity": score,
        "best_pair": list(best_pair),
    }


@tool("audit_stability_counterfactual_tool", args_schema=StabilityAuditInput)
def audit_stability_counterfactual_tool(
    skill_match_ratio: float,
    experience_gap: float,
    project_similarity: float,
    problem_solving: int,
    communication: int,
    technical_depth: int,
    current_decision: str,
    missing_skills: List[str],
    required_skills_count: int = 5,
) -> Dict[str, Any]:
    """Run local perturbation stress-tests and hypothetical sensitivity experiments via saved LR + FFN.

    Never modifies the FFN prediction; flags fragile_human_review=True when stability_score < 0.55.
    """
    lr_model, lr_scaler = _load_lr_artifacts()
    ffn_model, ffn_scaler, classes = _load_ffn_artifacts()
    lr_classes = list(lr_model.classes_)
    strong_idx = lr_classes.index("Strong Fit")
    mod_idx = lr_classes.index("Moderate Fit")

    def _lr_fit_prob(smr: float, eg: float, ps_sim: float) -> float:
        x = np.array([[smr, eg, ps_sim]], dtype=np.float64)
        p = lr_model.predict_proba(lr_scaler.transform(x))[0]
        return float(p[strong_idx] + p[mod_idx])

    def _ffn_probs_batch(rows: np.ndarray) -> np.ndarray:
        scaled = ffn_scaler.transform(rows.astype(np.float32))
        with torch.no_grad():
            logits = ffn_model(torch.tensor(scaled, dtype=torch.float32))
            return torch.softmax(logits, dim=-1).numpy()

    # 81-point perturbation grid: {-1,0,+1}^3 on interview scores x {-0.05,0,+0.05} on project_similarity
    sim_variants = [float(np.clip(project_similarity + ds, -1.0, 1.0)) for ds in (-0.05, 0.0, 0.05)]
    fit_prob_variants = [_lr_fit_prob(skill_match_ratio, experience_gap, sv) for sv in sim_variants]

    grid_rows: List[List[float]] = []
    for dps in (-1, 0, 1):
        ps_v = float(np.clip(problem_solving + dps, 1, 5))
        for dcm in (-1, 0, 1):
            cm_v = float(np.clip(communication + dcm, 1, 5))
            for dtd in (-1, 0, 1):
                td_v = float(np.clip(technical_depth + dtd, 1, 5))
                for fp_v in fit_prob_variants:
                    grid_rows.append([ps_v, cm_v, td_v, fp_v])

    grid_arr = np.array(grid_rows, dtype=np.float32)
    probs_mat = _ffn_probs_batch(grid_arr)
    pred_classes = [str(classes[int(i)]) for i in np.argmax(probs_mat, axis=1)]

    same_count = sum(1 for c in pred_classes if c == current_decision)
    stability_score = round(same_count / len(pred_classes), 4)
    flip_rate = round(1.0 - stability_score, 4)

    fragile_human_review = stability_score < 0.55
    if fragile_human_review:
        fragility_level = "Fragile / Borderline"
    elif stability_score < 0.80:
        fragility_level = "Moderate Stability"
    else:
        fragility_level = "High Stability"

    # Hypothetical model-sensitivity experiments (strictly NOT candidate evidence)
    experiments: List[Dict[str, Any]] = []
    base_fp = _lr_fit_prob(skill_match_ratio, experience_gap, project_similarity)
    base_ffn = _ffn_probs_batch(
        np.array([[problem_solving, communication, technical_depth, base_fp]], dtype=np.float32)
    )[0]
    hire_idx = list(classes).index("Hire")
    base_hire = round(float(base_ffn[hire_idx]), 4)

    if missing_skills:
        new_smr = min(1.0, skill_match_ratio + (1.0 / max(1, required_skills_count)))
        new_fp = _lr_fit_prob(new_smr, experience_gap, project_similarity)
        new_ffn = _ffn_probs_batch(
            np.array([[problem_solving, communication, technical_depth, new_fp]], dtype=np.float32)
        )[0]
        experiments.append(
            {
                "is_hypothetical": True,
                "experiment_type": "hypothetical_skill_addition",
                "hypothetical_change": f"Hypothetically adding 1 skill ({missing_skills[0]})",
                "hypothetical_fit_probability": round(new_fp, 4),
                "hypothetical_hire_probability": round(float(new_ffn[hire_idx]), 4),
                "hire_prob_delta": round(float(new_ffn[hire_idx]) - base_hire, 4),
                "hypothetical_top_class": str(classes[int(np.argmax(new_ffn))]),
            }
        )

    new_fp_exp = _lr_fit_prob(skill_match_ratio, experience_gap + 1.0, project_similarity)
    new_ffn_exp = _ffn_probs_batch(
        np.array([[problem_solving, communication, technical_depth, new_fp_exp]], dtype=np.float32)
    )[0]
    experiments.append(
        {
            "is_hypothetical": True,
            "experiment_type": "hypothetical_experience_gain",
            "hypothetical_change": "Hypothetically adding +1 year experience_gap",
            "hypothetical_fit_probability": round(new_fp_exp, 4),
            "hypothetical_hire_probability": round(float(new_ffn_exp[hire_idx]), 4),
            "hire_prob_delta": round(float(new_ffn_exp[hire_idx]) - base_hire, 4),
            "hypothetical_top_class": str(classes[int(np.argmax(new_ffn_exp))]),
        }
    )

    dims = [
        ("problem_solving", problem_solving),
        ("communication", communication),
        ("technical_depth", technical_depth),
    ]
    weakest_name, weakest_val = min(dims, key=lambda x: x[1])
    if weakest_val < 5:
        ps_e, cm_e, td_e = problem_solving, communication, technical_depth
        if weakest_name == "problem_solving":
            ps_e += 1
        elif weakest_name == "communication":
            cm_e += 1
        else:
            td_e += 1
        new_ffn_iv = _ffn_probs_batch(
            np.array([[ps_e, cm_e, td_e, base_fp]], dtype=np.float32)
        )[0]
        experiments.append(
            {
                "is_hypothetical": True,
                "experiment_type": "hypothetical_interview_score_shift",
                "hypothetical_change": f"Hypothetically raising simulated {weakest_name} from {weakest_val} to {weakest_val + 1}",
                "hypothetical_fit_probability": round(base_fp, 4),
                "hypothetical_hire_probability": round(float(new_ffn_iv[hire_idx]), 4),
                "hire_prob_delta": round(float(new_ffn_iv[hire_idx]) - base_hire, 4),
                "hypothetical_top_class": str(classes[int(np.argmax(new_ffn_iv))]),
            }
        )

    return {
        "stability_score": stability_score,
        "flip_rate": flip_rate,
        "fragility_level": fragility_level,
        "fragile_human_review": fragile_human_review,
        "fragility_rule": "stability_score < 0.55 triggers fragile human review without altering FFN prediction",
        "grid_evaluations": len(pred_classes),
        "hypothetical_sensitivity_experiments": {
            "is_hypothetical": True,
            "evidence_status": "NOT_CANDIDATE_EVIDENCE",
            "disclaimer": (
                "Hypothetical model-sensitivity experiment showing how the trained LR/FFN models "
                "respond to synthetic input changes; does not represent actual candidate skills, "
                "abilities, or verified improvement."
            ),
            "experiments": experiments,
        },
    }
