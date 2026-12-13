"""Phase 2 data validator and split/manifest generator for HireMind."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Set

import pandas as pd

from src.config import (
    BANNED_PII_FIELDS,
    CANDIDATES_FILE,
    DECISION_CLASSES,
    EMBEDDING_MODEL_NAME,
    EVAL_CASES_FILE,
    EVAL_DIFFICULTIES,
    FIT_CLASSES,
    FIT_TRAIN_FILE,
    INTERVIEW_FEEDBACK_FILE,
    JOB_ROLES_FILE,
    MANIFEST_FILE,
    RANDOM_SEED,
    TEST_SPLIT_IDS_FILE,
)

_PII_TEXT_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{4}\b"),
    "explicit_age": re.compile(r"\b(?:age|aged)\s*[:=]?\s*\d{2}\b", re.IGNORECASE),
    "explicit_demographic": re.compile(
        r"\b(?:gender|sex|religion|caste)\s*[:=]\s*[A-Za-z]+\b", re.IGNORECASE
    ),
}


def validate_all_data(
    split_notes: Dict[str, Any] | None = None,
    fit_noisy_rows: List[Dict[str, Any]] | None = None,
    fb_noisy_rows: List[Dict[str, Any]] | None = None,
    overwrite_metadata: bool = False,
) -> Dict[str, Any]:
    """Run Phase 2 validation across all five datasets and emit split/manifest JSONs."""
    errors: List[str] = []
    warnings: List[str] = []

    candidates: List[Dict[str, Any]] = json.loads(
        CANDIDATES_FILE.read_text(encoding="utf-8")
    )
    roles: List[Dict[str, Any]] = json.loads(
        JOB_ROLES_FILE.read_text(encoding="utf-8")
    )
    fit_df = pd.read_csv(FIT_TRAIN_FILE)
    fb_df = pd.read_csv(INTERVIEW_FEEDBACK_FILE)
    eval_cases: List[Dict[str, Any]] = json.loads(
        EVAL_CASES_FILE.read_text(encoding="utf-8")
    )

    # 1. Schema & required field checks
    cand_required_keys = {"candidate_id", "resume_text", "skills", "experience_years", "projects"}
    for i, c in enumerate(candidates):
        if not cand_required_keys.issubset(c.keys()):
            errors.append(f"Candidate row {i} missing keys: {cand_required_keys - set(c.keys())}")
        if not isinstance(c.get("skills"), list):
            errors.append(f"Candidate {c.get('candidate_id')} skills must be a list")
        if not isinstance(c.get("projects"), list):
            errors.append(f"Candidate {c.get('candidate_id')} projects must be a list")
        exp = c.get("experience_years")
        if exp is not None and (not isinstance(exp, (int, float)) or exp < 0):
            errors.append(f"Candidate {c.get('candidate_id')} invalid experience_years: {exp}")

    role_required_keys = {"role_id", "title", "required_skills", "min_experience", "preferred_projects"}
    for i, r in enumerate(roles):
        if not role_required_keys.issubset(r.keys()):
            errors.append(f"Role row {i} missing keys: {role_required_keys - set(r.keys())}")
        if not r.get("required_skills"):
            errors.append(f"Role {r.get('role_id')} must have >=1 required_skill")

    fit_cols = [
        "candidate_id",
        "job_id",
        "skill_match_ratio",
        "experience_gap",
        "project_similarity",
        "fit_label",
    ]
    if list(fit_df.columns) != fit_cols:
        errors.append(f"fit_train.csv columns mismatch: {list(fit_df.columns)}")
    if not fit_df["skill_match_ratio"].between(0.0, 1.0).all():
        errors.append("fit_train.csv has skill_match_ratio outside [0, 1]")
    if not fit_df["project_similarity"].between(-1.0, 1.0).all():
        errors.append("fit_train.csv has project_similarity outside [-1, 1]")
    if not set(fit_df["fit_label"]).issubset(FIT_CLASSES):
        errors.append(f"fit_train.csv invalid fit_label values: {set(fit_df['fit_label'])}")

    fb_cols = [
        "candidate_id",
        "job_id",
        "problem_solving",
        "communication",
        "technical_depth",
        "fit_probability",
        "decision",
    ]
    if list(fb_df.columns) != fb_cols:
        errors.append(f"interview_feedback.csv columns mismatch: {list(fb_df.columns)}")
    for score_col in ("problem_solving", "communication", "technical_depth"):
        if not fb_df[score_col].between(1, 5).all():
            errors.append(f"interview_feedback.csv {score_col} outside [1, 5]")
    if not fb_df["fit_probability"].between(0.0, 1.0).all():
        errors.append("interview_feedback.csv fit_probability outside [0, 1]")
    if not set(fb_df["decision"]).issubset(DECISION_CLASSES):
        errors.append(f"interview_feedback.csv invalid decision values: {set(fb_df['decision'])}")

    eval_required_keys = {
        "case_id",
        "record_id",
        "difficulty",
        "job_id",
        "expected_decision",
        "similar_group",
        "why",
    }
    for i, ec in enumerate(eval_cases):
        if not eval_required_keys.issubset(ec.keys()):
            errors.append(f"eval_cases[{i}] missing keys: {eval_required_keys - set(ec.keys())}")
        if ec.get("difficulty") not in EVAL_DIFFICULTIES:
            errors.append(f"eval_cases[{i}] invalid difficulty: {ec.get('difficulty')}")
        if ec.get("expected_decision") not in DECISION_CLASSES:
            errors.append(f"eval_cases[{i}] invalid expected_decision: {ec.get('expected_decision')}")

    # Foreign-key integrity
    cand_ids = [c["candidate_id"] for c in candidates]
    role_ids = [r["role_id"] for r in roles]
    cand_id_set = set(cand_ids)
    role_id_set = set(role_ids)

    if not set(fit_df["candidate_id"]).issubset(cand_id_set):
        errors.append("fit_train.csv references unknown candidate_id")
    if not set(fit_df["job_id"]).issubset(role_id_set):
        errors.append("fit_train.csv references unknown job_id")
    if not set(fb_df["candidate_id"]).issubset(cand_id_set):
        errors.append("interview_feedback.csv references unknown candidate_id")
    if not set(fb_df["job_id"]).issubset(role_id_set):
        errors.append("interview_feedback.csv references unknown job_id")
    if not {e["record_id"] for e in eval_cases}.issubset(cand_id_set):
        errors.append("eval_cases.json references unknown record_id")
    if not {e["job_id"] for e in eval_cases}.issubset(role_id_set):
        errors.append("eval_cases.json references unknown job_id")

    # Canonical skill spelling check
    canonical_skills: Set[str] = {s for r in roles for s in r["required_skills"]}
    for c in candidates:
        for s in c.get("skills") or []:
            if not isinstance(s, str) or not s.strip():
                errors.append(f"Candidate {c['candidate_id']} has blank skill entry")
    # Warn if any required skill never appears in candidates
    appeared_skills = {s for c in candidates for s in (c.get("skills") or [])}
    missing_canon = canonical_skills - appeared_skills
    if missing_canon:
        warnings.append(f"Canonical required skills never seen in candidates: {sorted(missing_canon)}")

    # 2. Class balance & count checks
    if len(candidates) < 150:
        errors.append(f"Expected >=150 candidates, got {len(candidates)}")
    if len(roles) != 10:
        warnings.append(f"Expected 10 job roles, got {len(roles)}")
    if not (300 <= len(fit_df) <= 400):
        errors.append(f"fit_train.csv must have 300-400 rows, got {len(fit_df)}")
    if not (300 <= len(fb_df) <= 400):
        errors.append(f"interview_feedback.csv must have 300-400 rows, got {len(fb_df)}")

    fit_counts = fit_df["fit_label"].value_counts().to_dict()
    for cls in FIT_CLASSES:
        if fit_counts.get(cls, 0) != 70:
            errors.append(f"Expected 70 rows for fit class '{cls}', got {fit_counts.get(cls, 0)}")

    fb_counts = fb_df["decision"].value_counts().to_dict()
    for cls in DECISION_CLASSES:
        if fb_counts.get(cls, 0) < 110:
            errors.append(f"Imbalanced decision class '{cls}': {fb_counts.get(cls, 0)}")

    # 3. Missing values & duplicate checks
    if len(cand_ids) != len(cand_id_set):
        errors.append("Duplicate candidate_id values in candidates.json")
    if len(role_ids) != len(role_id_set):
        errors.append("Duplicate role_id values in job_roles.json")
    eval_case_ids = [e["case_id"] for e in eval_cases]
    if len(eval_case_ids) != len(set(eval_case_ids)):
        errors.append("Duplicate case_id values in eval_cases.json")
    if fit_df.isna().any().any():
        errors.append("fit_train.csv contains NaN values")
    if fb_df.isna().any().any():
        errors.append("interview_feedback.csv contains NaN values")
    if fit_df.duplicated(subset=["candidate_id", "job_id"]).any():
        errors.append("Duplicate (candidate_id, job_id) pairs in fit_train.csv")
    if fb_df.duplicated(subset=["candidate_id", "job_id"]).any():
        errors.append("Duplicate (candidate_id, job_id) pairs in interview_feedback.csv")

    # Verify required edge cases exist (zero experience + missing info)
    zero_exp_cands = [c["candidate_id"] for c in candidates if c["experience_years"] == 0]
    null_exp_cands = [c["candidate_id"] for c in candidates if c["experience_years"] is None]
    empty_skills_cands = [c["candidate_id"] for c in candidates if len(c["skills"]) == 0]
    empty_resume_cands = [c["candidate_id"] for c in candidates if not str(c["resume_text"]).strip()]
    if not zero_exp_cands:
        errors.append("No valid experience_years == 0 candidates found")
    if not (null_exp_cands and empty_skills_cands and empty_resume_cands):
        errors.append("Missing one or more required missing-information edge cases")

    # Similar-group pair verification
    group_counts: Dict[str, int] = {}
    for ec in eval_cases:
        grp = ec.get("similar_group", "")
        if grp:
            group_counts[grp] = group_counts.get(grp, 0) + 1
    valid_pairs = [g for g, cnt in group_counts.items() if cnt >= 2]
    if len(eval_cases) < 12:
        errors.append(f"Expected >=12 eval_cases, got {len(eval_cases)}")
    if len(valid_pairs) < 5:
        errors.append(f"Expected >=5 similar-candidate pairs, got {len(valid_pairs)}")

    # 4. Zero PII check
    pii_hits: List[str] = []
    for c in candidates:
        for key in c.keys():
            if key.lower() in BANNED_PII_FIELDS:
                pii_hits.append(f"{c['candidate_id']}: banned key '{key}'")
        text_blob = " ".join(
            [str(c.get("resume_text") or "")] + [str(p) for p in (c.get("projects") or [])]
        )
        for pat_name, pat in _PII_TEXT_PATTERNS.items():
            if pat.search(text_blob):
                pii_hits.append(f"{c['candidate_id']}: matched PII pattern '{pat_name}'")
    if pii_hits:
        errors.append(f"PII detected: {pii_hits}")

    # 5. Train / Test / Eval candidate isolation check
    if split_notes:
        train_cands = list(split_notes["train_candidate_ids"])
        test_cands = list(split_notes["test_candidate_ids"])
        eval_cands = list(split_notes["eval_candidate_ids"])
    else:
        eval_cands = sorted({e["record_id"] for e in eval_cases})
        test_cands = sorted(
            {f"C{i:03d}" for i in range(117, 145)} & cand_id_set
        )
        train_cands = sorted(cand_id_set - set(test_cands) - set(eval_cands))

    train_set, test_set, eval_set = set(train_cands), set(test_cands), set(eval_cands)
    if not train_set.isdisjoint(test_set):
        errors.append(f"Overlap between train and test candidates: {sorted(train_set & test_set)}")
    if not train_set.isdisjoint(eval_set):
        errors.append(f"Overlap between train and eval candidates: {sorted(train_set & eval_set)}")
    if not test_set.isdisjoint(eval_set):
        errors.append(f"Overlap between test and eval candidates: {sorted(test_set & eval_set)}")

    fit_cands = set(fit_df["candidate_id"])
    fb_cands = set(fb_df["candidate_id"])
    if not fit_cands.isdisjoint(eval_set):
        errors.append(f"Eval candidates leaked into fit_train.csv: {sorted(fit_cands & eval_set)}")
    if not fb_cands.isdisjoint(eval_set):
        errors.append(f"Eval candidates leaked into interview_feedback.csv: {sorted(fb_cands & eval_set)}")

    fit_train_indices = fit_df.index[fit_df["candidate_id"].isin(train_set)].tolist()
    fit_test_indices = fit_df.index[fit_df["candidate_id"].isin(test_set)].tolist()
    fb_train_indices = fb_df.index[fb_df["candidate_id"].isin(train_set)].tolist()
    fb_test_indices = fb_df.index[fb_df["candidate_id"].isin(test_set)].tolist()

    # Check per-split class counts
    fit_train_cls = fit_df.loc[fit_train_indices, "fit_label"].value_counts().to_dict()
    fit_test_cls = fit_df.loc[fit_test_indices, "fit_label"].value_counts().to_dict()
    fb_train_cls = fb_df.loc[fb_train_indices, "decision"].value_counts().to_dict()
    fb_test_cls = fb_df.loc[fb_test_indices, "decision"].value_counts().to_dict()

    for cls in FIT_CLASSES:
        if fit_train_cls.get(cls, 0) != 56 or fit_test_cls.get(cls, 0) != 14:
            errors.append(
                f"Split class mismatch for '{cls}': train={fit_train_cls.get(cls, 0)}, test={fit_test_cls.get(cls, 0)}"
            )

    # 6. Write test_split_ids.json
    if (TEST_SPLIT_IDS_FILE.exists() or MANIFEST_FILE.exists()) and not overwrite_metadata:
        warnings.append("Split/manifest files already existed; skipped overwrite.")
    else:
        split_payload = {
            "random_seed": RANDOM_SEED,
            "train_candidate_ids": train_cands,
            "test_candidate_ids": test_cands,
            "eval_candidate_ids": eval_cands,
            "fit_train_row_indices": {
                "train": fit_train_indices,
                "test": fit_test_indices,
            },
            "interview_feedback_row_indices": {
                "train": fb_train_indices,
                "test": fb_test_indices,
            },
            "isolation_verified": len(errors) == 0,
        }
        TEST_SPLIT_IDS_FILE.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

        # 7. Write synthetic_data_manifest.json
        manifest_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generation_method": (
                "Deterministic Python synthetic generator (src/data_gen.py, seed=42) "
                "using domain-authored role templates and local Hugging Face embeddings "
                f"({EMBEDDING_MODEL_NAME}) for project_similarity."
            ),
            "fit_probability_status": (
                "provisional_day1_pending_day2_oof_lr — Day 2 will replace training "
                "fit_probability values with 5-fold StratifiedGroupKFold(groups=candidate_id) "
                "out-of-fold Logistic Regression predictions before FFN training."
            ),
            "labelling_method": {
                "fit_train.csv": (
                    "Composite weighted function of skill_match_ratio, normalized experience_gap, "
                    "and all-MiniLM-L6-v2 project_similarity plus Gaussian boundary noise."
                ),
                "interview_feedback.csv": (
                    "Jointly determined from simulated interview scores (1-5) and fit strength, "
                    "including cross-signal Hold/borderline cases."
                ),
                "eval_cases.json": (
                    "Manually authored expected decisions and justifications created prior to "
                    "model/system execution."
                ),
            },
            "record_counts": {
                "candidates": len(candidates),
                "job_roles": len(roles),
                "fit_train_rows": len(fit_df),
                "fit_train_class_counts": fit_counts,
                "fit_train_split_counts": {"train": fit_train_cls, "test": fit_test_cls},
                "interview_feedback_rows": len(fb_df),
                "interview_decision_counts": fb_counts,
                "interview_split_counts": {"train": fb_train_cls, "test": fb_test_cls},
                "eval_cases": len(eval_cases),
                "similar_groups": group_counts,
            },
            "special_and_noisy_records": {
                "zero_experience_candidate_ids": zero_exp_cands,
                "missing_info_candidate_ids": {
                    "null_experience_years": null_exp_cands,
                    "empty_skills": empty_skills_cands,
                    "empty_resume_text": empty_resume_cands,
                },
                "noisy_candidate_ids": (split_notes or {}).get("noisy_candidate_ids", []),
                "borderline_candidate_ids": (split_notes or {}).get("borderline_candidate_ids", []),
                "fit_train_noisy_or_borderline_rows": fit_noisy_rows or [],
                "interview_feedback_noisy_or_borderline_rows": fb_noisy_rows or [],
            },
            "validation_summary": {
                "zero_pii_passed": len(pii_hits) == 0,
                "candidate_isolation_passed": (
                    train_set.isdisjoint(test_set)
                    and train_set.isdisjoint(eval_set)
                    and test_set.isdisjoint(eval_set)
                ),
                "errors": errors,
                "warnings": warnings,
                "passed": len(errors) == 0,
            },
        }
        MANIFEST_FILE.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "files_generated": [str(TEST_SPLIT_IDS_FILE), str(MANIFEST_FILE)],
        "counts": {
            "candidates": len(candidates),
            "train_candidates": len(train_cands),
            "test_candidates": len(test_cands),
            "eval_candidates": len(eval_cands),
            "fit_train_rows": len(fit_df),
            "fit_train_classes": fit_counts,
            "interview_feedback_rows": len(fb_df),
            "interview_decision_classes": fb_counts,
            "eval_cases": len(eval_cases),
            "similar_pairs": len(valid_pairs),
            "zero_experience_candidates": zero_exp_cands,
            "missing_info_candidates": sorted(
                set(null_exp_cands + empty_skills_cands + empty_resume_cands)
            ),
        },
    }


if __name__ == "__main__":
    report = validate_all_data(overwrite_metadata=True)
    print(json.dumps(report, indent=2))
