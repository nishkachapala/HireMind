"""Synthetic data generator for HireMind (Day 1 - Phase 1).

Generates strictly PII-free synthetic records with zero train/test/eval candidate
leakage, balanced classes, valid zero-experience entries, missing-info edge
cases, and noisy/borderline cases tracked for reproducibility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CANDIDATES_FILE,
    DATA_DIR,
    DECISION_CLASSES,
    EVAL_CASES_FILE,
    FIT_CLASSES,
    FIT_TRAIN_FILE,
    INTERVIEW_FEEDBACK_FILE,
    JOB_ROLES_FILE,
    RANDOM_SEED,
    ensure_directories,
)
from src.embeddings import embed_texts, load_embedding_model, sanitize_candidate_record


def build_job_roles() -> List[Dict[str, Any]]:
    """Define 10 canonical job roles with required skills and preferred projects."""
    return [
        {
            "role_id": "J001",
            "title": "Data Scientist",
            "required_skills": ["Python", "ML", "Statistics", "SQL", "Pandas"],
            "min_experience": 2,
            "preferred_projects": [
                "customer churn prediction model",
                "fraud detection scoring pipeline",
                "A/B experimentation analytics engine",
            ],
        },
        {
            "role_id": "J002",
            "title": "Backend Python Engineer",
            "required_skills": ["Python", "FastAPI", "SQL", "Docker", "REST APIs"],
            "min_experience": 2,
            "preferred_projects": [
                "scalable microservice backend",
                "distributed task queue service",
                "high-throughput API gateway",
            ],
        },
        {
            "role_id": "J003",
            "title": "Machine Learning Engineer",
            "required_skills": ["Python", "PyTorch", "ML", "Docker", "MLOps"],
            "min_experience": 3,
            "preferred_projects": [
                "real-time neural model serving",
                "recommendation ranking engine",
                "automated feature store pipeline",
            ],
        },
        {
            "role_id": "J004",
            "title": "Junior Data Analyst",
            "required_skills": ["SQL", "Python", "Excel", "Data Visualization", "Statistics"],
            "min_experience": 0,
            "preferred_projects": [
                "sales KPI reporting dashboard",
                "cohort retention analysis",
                "marketing funnel conversion report",
            ],
        },
        {
            "role_id": "J005",
            "title": "Cloud DevOps Engineer",
            "required_skills": ["AWS", "Docker", "Kubernetes", "Terraform", "CI/CD"],
            "min_experience": 3,
            "preferred_projects": [
                "multi-region Kubernetes cluster",
                "infrastructure as code automation",
                "zero-downtime CI/CD deployment pipeline",
            ],
        },
        {
            "role_id": "J006",
            "title": "Full Stack Developer",
            "required_skills": ["TypeScript", "React", "Node.js", "SQL", "REST APIs"],
            "min_experience": 2,
            "preferred_projects": [
                "SaaS team collaboration web app",
                "interactive analytics web portal",
                "e-commerce checkout platform",
            ],
        },
        {
            "role_id": "J007",
            "title": "Cybersecurity Analyst",
            "required_skills": [
                "Network Security",
                "SIEM",
                "Python",
                "Incident Response",
                "Vulnerability Assessment",
            ],
            "min_experience": 2,
            "preferred_projects": [
                "SIEM threat correlation ruleset",
                "automated vulnerability scanner",
                "security incident triage playbook",
            ],
        },
        {
            "role_id": "J008",
            "title": "Data Engineer",
            "required_skills": ["Python", "SQL", "Spark", "Airflow", "ETL"],
            "min_experience": 2,
            "preferred_projects": [
                "streaming ETL data pipeline",
                "cloud data warehouse migration",
                "automated data quality framework",
            ],
        },
        {
            "role_id": "J009",
            "title": "NLP and GenAI Engineer",
            "required_skills": ["Python", "PyTorch", "NLP", "LangChain", "Vector Search"],
            "min_experience": 1,
            "preferred_projects": [
                "RAG document retrieval assistant",
                "domain text classification system",
                "semantic vector search engine",
            ],
        },
        {
            "role_id": "J010",
            "title": "Product Analytics Engineer",
            "required_skills": ["SQL", "Python", "dbt", "A/B Testing", "Data Visualization"],
            "min_experience": 1,
            "preferred_projects": [
                "product telemetry dbt data models",
                "experimentation metrics layer",
                "user journey funnel tracker",
            ],
        },
    ]


_PROJECT_VARIANTS: Dict[str, Dict[str, List[str]]] = {
    "J001": {
        "strong": [
            "end-to-end customer churn prediction pipeline",
            "credit fraud detection classifier with validation",
            "statistical A/B testing experimentation suite",
        ],
        "medium": [
            "tabular predictive modeling notebook",
            "exploratory data analysis on retail transactions",
        ],
        "weak": ["basic spreadsheet summary script"],
    },
    "J002": {
        "strong": [
            "containerized FastAPI microservice architecture",
            "distributed async worker and REST API gateway",
            "PostgreSQL-backed order processing service",
        ],
        "medium": [
            "internal CRUD web backend service",
            "JSON REST endpoint wrapper for reporting",
        ],
        "weak": ["command-line file organizer script"],
    },
    "J003": {
        "strong": [
            "low-latency PyTorch model serving API",
            "neural recommendation ranking system in Docker",
            "CI-driven feature store and MLOps pipeline",
        ],
        "medium": [
            "offline PyTorch image classifier prototype",
            "batch model scoring script",
        ],
        "weak": ["static HTML portfolio webpage"],
    },
    "J004": {
        "strong": [
            "executive sales KPI dashboard in SQL and Python",
            "customer cohort retention and funnel analysis",
            "automated weekly marketing performance report",
        ],
        "medium": [
            "CSV revenue trend workbook",
            "SQL reporting queries for inventory",
        ],
        "weak": ["manual text formatting utility"],
    },
    "J005": {
        "strong": [
            "multi-region AWS Kubernetes cluster via Terraform",
            "automated zero-downtime CI/CD release pipeline",
            "container observability and autoscaling stack",
        ],
        "medium": [
            "single-node Docker Compose deployment setup",
            "shell script for server backups",
        ],
        "weak": ["desktop spreadsheet macro"],
    },
    "J006": {
        "strong": [
            "TypeScript React SaaS collaboration platform",
            "full-stack Node.js analytics portal with SQL",
            "responsive e-commerce checkout and REST API",
        ],
        "medium": [
            "React single-page dashboard frontend",
            "Node.js form submission server",
        ],
        "weak": ["offline data cleaning script"],
    },
    "J007": {
        "strong": [
            "SIEM log correlation and threat alerting rules",
            "Python automated vulnerability assessment scanner",
            "incident response triage automation playbook",
        ],
        "medium": [
            "network port audit utility in Python",
            "firewall log parser report",
        ],
        "weak": ["blog CMS template setup"],
    },
    "J008": {
        "strong": [
            "Spark and Airflow streaming ETL data pipeline",
            "cloud lakehouse warehouse migration workflow",
            "automated schema and data quality validation suite",
        ],
        "medium": [
            "scheduled Python CSV-to-SQL loader",
            "daily batch aggregation job",
        ],
        "weak": ["static landing page design"],
    },
    "J009": {
        "strong": [
            "LangChain RAG assistant with semantic vector search",
            "PyTorch domain text classification pipeline",
            "hybrid vector retrieval and citation evaluator",
        ],
        "medium": [
            "keyword FAQ matching prototype",
            "basic sentiment polarity script",
        ],
        "weak": ["SQL billing summary query"],
    },
    "J010": {
        "strong": [
            "dbt telemetry transformation models and lineage",
            "product A/B experimentation metrics layer",
            "interactive user journey funnel dashboard",
        ],
        "medium": [
            "ad-hoc SQL funnel conversion query",
            "weekly retention chart script",
        ],
        "weak": ["network packet capture test"],
    },
}

_ALL_CANONICAL_SKILLS = [
    "Python",
    "ML",
    "Statistics",
    "SQL",
    "Pandas",
    "FastAPI",
    "Docker",
    "REST APIs",
    "PyTorch",
    "MLOps",
    "Excel",
    "Data Visualization",
    "AWS",
    "Kubernetes",
    "Terraform",
    "CI/CD",
    "TypeScript",
    "React",
    "Node.js",
    "Network Security",
    "SIEM",
    "Incident Response",
    "Vulnerability Assessment",
    "Spark",
    "Airflow",
    "ETL",
    "NLP",
    "LangChain",
    "Vector Search",
    "dbt",
    "A/B Testing",
]


def _make_candidate(
    cid: str,
    role: Dict[str, Any],
    tier: str,
    rng: np.random.Generator,
    force_zero_exp: bool = False,
    noisy_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Create one strictly PII-free synthetic candidate aligned to a role tier."""
    req = list(role["required_skills"])
    min_exp = int(role["min_experience"])
    role_id = role["role_id"]
    other_skills = [s for s in _ALL_CANONICAL_SKILLS if s not in req]

    if tier == "strong":
        n_match = len(req)
        matched = list(req)
        # Add 2-3 skills (including occasional cross-role overlap) for richer multi-role strong/moderate pairs
        extras = list(rng.choice(other_skills, size=int(rng.integers(2, 4)), replace=False))
        skills = matched + extras
        exp = 0 if force_zero_exp else int(min_exp + rng.integers(2, 6))
        projects = list(rng.choice(_PROJECT_VARIANTS[role_id]["strong"], size=2, replace=False))
        depth_phrase = "Designed, validated, and deployed production-grade systems"
    elif tier == "moderate":
        n_match = int(rng.choice([3, 4]))
        matched = list(rng.choice(req, size=min(n_match, len(req)), replace=False))
        extras = list(rng.choice(other_skills, size=int(rng.integers(1, 3)), replace=False))
        skills = matched + extras
        exp = 0 if force_zero_exp else max(0, int(min_exp + rng.integers(0, 3)))
        projects = [
            str(rng.choice(_PROJECT_VARIANTS[role_id]["strong"])),
            str(rng.choice(_PROJECT_VARIANTS[role_id]["medium"])),
        ]
        depth_phrase = "Implemented core workflows and contributed to team deliverables"
    elif tier == "borderline":
        n_match = int(rng.choice([2, 3]))
        matched = list(rng.choice(req, size=min(n_match, len(req)), replace=False))
        extras = list(rng.choice(other_skills, size=2, replace=False))
        skills = matched + extras
        exp = 0 if force_zero_exp else max(0, int(min_exp + rng.choice([-1, 0, 1])))
        projects = list(rng.choice(_PROJECT_VARIANTS[role_id]["medium"], size=2, replace=False))
        depth_phrase = "Built prototype modules with partial coverage of role requirements"
    elif tier == "weak":
        n_match = int(rng.choice([1, 2]))
        matched = list(rng.choice(req, size=n_match, replace=False))
        extras = list(rng.choice(other_skills, size=2, replace=False))
        skills = matched + extras
        exp = 0 if force_zero_exp else max(0, int(min_exp - rng.integers(0, 3)))
        projects = [
            str(rng.choice(_PROJECT_VARIANTS[role_id]["medium"])),
            str(rng.choice(_PROJECT_VARIANTS[role_id]["weak"])),
        ]
        depth_phrase = "Completed introductory coursework and small-scale utility tasks"
    else:  # mismatch
        n_match = int(rng.choice([0, 1]))
        matched = list(rng.choice(req, size=n_match, replace=False)) if n_match else []
        extras = list(rng.choice(other_skills, size=3, replace=False))
        skills = matched + extras
        exp = 0 if force_zero_exp else int(rng.integers(0, 3))
        projects = [str(rng.choice(_PROJECT_VARIANTS[role_id]["weak"]))]
        depth_phrase = "Background focused on unrelated tooling and non-target workflows"

    skills = [str(s) for s in dict.fromkeys(skills)]
    exp_label = "0 years (entry-level)" if exp == 0 else f"{exp} years"
    extra_clause = f" {noisy_note}." if noisy_note else ""
    resume_text = (
        f"Candidate with {exp_label} of technical experience across "
        f"{', '.join(skills)}. {depth_phrase}, including "
        f"{' and '.join(projects)}.{extra_clause}"
    )

    return sanitize_candidate_record(
        {
            "candidate_id": cid,
            "resume_text": resume_text,
            "skills": skills,
            "experience_years": exp,
            "projects": [str(p) for p in projects],
        }
    )


def generate_candidates(
    roles: List[Dict[str, Any]],
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate 160 synthetic candidates partitioned into train (116), test (28), eval (16)."""
    candidates: List[Dict[str, Any]] = []
    # Weight strong/moderate higher so aligned pairs yield >=56 train / >=14 test Strong Fit rows;
    # cross-role pairs naturally supply abundant Borderline, Weak Fit, and Mismatch rows.
    tiers = [
        "strong",
        "strong",
        "moderate",
        "moderate",
        "borderline",
        "weak",
        "mismatch",
    ]
    # Related role pairs that share domain overlap to ensure >=56 train / >=14 test Strong Fit rows
    related_role_pairs = {
        "J001": "J004",
        "J002": "J006",
        "J003": "J009",
        "J004": "J010",
        "J005": "J002",
        "J006": "J002",
        "J007": "J001",
        "J008": "J001",
        "J009": "J003",
        "J010": "J004",
    }

    noisy_candidate_ids: List[str] = []
    borderline_candidate_ids: List[str] = []
    zero_experience_candidate_ids: List[str] = []
    missing_info_candidate_ids: List[str] = []

    train_zero_ids = {"C015", "C045", "C075", "C105"}
    test_zero_ids = {"C125", "C138"}
    train_noisy_ids = {"C011", "C024", "C037", "C053", "C068", "C082", "C097", "C112"}
    test_noisy_ids = {"C121", "C134", "C142"}

    # 1. Training candidates: C001 - C116 (116)
    for idx in range(1, 117):
        cid = f"C{idx:03d}"
        role = roles[(idx - 1) % len(roles)]
        tier = tiers[((idx - 1) // len(roles) + (idx % 3)) % len(tiers)]
        force_zero = cid in train_zero_ids
        noisy_note = None
        if cid in train_noisy_ids:
            noisy_note = "Transitioned across domains with mixed production depth"
            noisy_candidate_ids.append(cid)
        if tier == "borderline":
            borderline_candidate_ids.append(cid)
        if force_zero:
            zero_experience_candidate_ids.append(cid)
        cand = _make_candidate(
            cid, role, tier, rng, force_zero_exp=force_zero, noisy_note=noisy_note
        )
        if tier == "strong" and role["role_id"] in related_role_pairs and not force_zero:
            sec_id = related_role_pairs[role["role_id"]]
            sec_role = next(r for r in roles if r["role_id"] == sec_id)
            cand["skills"] = list(dict.fromkeys(cand["skills"] + sec_role["required_skills"]))
            cand["projects"] = list(
                dict.fromkeys(cand["projects"] + [_PROJECT_VARIANTS[sec_id]["strong"][0]])
            )
            cand["resume_text"] += f" Also delivered {_PROJECT_VARIANTS[sec_id]['strong'][0]}."
        candidates.append(cand)

    # 2. Test candidates: C117 - C144 (28)
    for idx in range(117, 145):
        cid = f"C{idx:03d}"
        role = roles[(idx - 117) % len(roles)]
        tier = tiers[(idx - 117) % len(tiers)]
        force_zero = cid in test_zero_ids
        noisy_note = None
        if cid in test_noisy_ids:
            noisy_note = "Cross-functional experience with partial deployment ownership"
            noisy_candidate_ids.append(cid)
        if tier == "borderline":
            borderline_candidate_ids.append(cid)
        if force_zero:
            zero_experience_candidate_ids.append(cid)
        cand = _make_candidate(
            cid, role, tier, rng, force_zero_exp=force_zero, noisy_note=noisy_note
        )
        # For strong test candidates, add overlapping skills/projects for a secondary role
        if tier == "strong" and role["role_id"] in related_role_pairs and not force_zero:
            sec_id = related_role_pairs[role["role_id"]]
            sec_role = next(r for r in roles if r["role_id"] == sec_id)
            cand["experience_years"] = max(
                int(cand["experience_years"]), int(sec_role["min_experience"]) + 2
            )
            cand["skills"] = list(dict.fromkeys(cand["skills"] + sec_role["required_skills"]))
            cand["projects"] = list(
                dict.fromkeys(cand["projects"] + _PROJECT_VARIANTS[sec_id]["strong"][:2])
            )
            cand["resume_text"] += f" Also delivered {_PROJECT_VARIANTS[sec_id]['strong'][0]}."
        elif tier == "moderate" and role["role_id"] in related_role_pairs and not force_zero:
            sec_id = related_role_pairs[role["role_id"]]
            sec_role = next(r for r in roles if r["role_id"] == sec_id)
            sec_req = sec_role["required_skills"]
            cand["experience_years"] = max(
                int(cand["experience_years"]), int(sec_role["min_experience"])
            )
            cand["skills"] = list(dict.fromkeys(cand["skills"] + sec_req[:3]))
            cand["projects"] = list(
                dict.fromkeys(cand["projects"] + [_PROJECT_VARIANTS[sec_id]["medium"][0]])
            )
            cand["resume_text"] += f" Contributed to {_PROJECT_VARIANTS[sec_id]['medium'][0]}."
        elif tier == "borderline" and cid in {"C121", "C128", "C135"} and not force_zero:
            sec_id = related_role_pairs[role["role_id"]]
            sec_role = next(r for r in roles if r["role_id"] == sec_id)
            cand["experience_years"] = max(
                int(cand["experience_years"]), int(sec_role["min_experience"])
            )
            cand["skills"] = list(dict.fromkeys(cand["skills"] + sec_role["required_skills"][:4]))
            cand["projects"] = list(
                dict.fromkeys(cand["projects"] + [_PROJECT_VARIANTS[sec_id]["medium"][0]])
            )
            cand["resume_text"] += f" Assisted with {_PROJECT_VARIANTS[sec_id]['medium'][0]}."
        candidates.append(cand)

    # 3. Evaluation candidates: C145 - C160 (16) -> 5 similar pairs + 6 standalone/edge cases
    eval_specs: List[Dict[str, Any]] = [
        # Pair G1 (J001 - Strong Hire)
        {
            "candidate_id": "C145",
            "resume_text": "Candidate with 4 years of applied data science experience using Python, ML, Statistics, SQL, and Pandas. Built production customer churn prediction model and A/B experimentation analytics engine.",
            "skills": ["Python", "ML", "Statistics", "SQL", "Pandas"],
            "experience_years": 4,
            "projects": ["customer churn prediction model", "A/B experimentation analytics engine"],
        },
        {
            "candidate_id": "C146",
            "resume_text": "Candidate with 4 years of data science work in Python, ML, Statistics, SQL, and Pandas. Deployed fraud detection scoring pipeline and customer churn prediction model in production.",
            "skills": ["Python", "ML", "Statistics", "SQL", "Pandas"],
            "experience_years": 4,
            "projects": ["fraud detection scoring pipeline", "customer churn prediction model"],
        },
        # Pair G2 (J002 - Borderline Hold)
        {
            "candidate_id": "C147",
            "resume_text": "Candidate with 2 years of backend scripting using Python, SQL, and REST APIs. Built internal CRUD web backend service but lacks Docker and FastAPI production scale.",
            "skills": ["Python", "SQL", "REST APIs"],
            "experience_years": 2,
            "projects": ["internal CRUD web backend service"],
        },
        {
            "candidate_id": "C148",
            "resume_text": "Candidate with 2 years of backend development with Python, SQL, and REST APIs. Delivered JSON REST endpoint wrapper for reporting without Docker or FastAPI experience.",
            "skills": ["Python", "SQL", "REST APIs"],
            "experience_years": 2,
            "projects": ["JSON REST endpoint wrapper for reporting"],
        },
        # Pair G3 (J003 - Weak/Mismatch Reject)
        {
            "candidate_id": "C149",
            "resume_text": "Candidate with 1 year of spreadsheet and basic BI work using Excel and SQL. Created static HTML portfolio webpage and basic revenue charts.",
            "skills": ["Excel", "SQL"],
            "experience_years": 1,
            "projects": ["static HTML portfolio webpage"],
        },
        {
            "candidate_id": "C150",
            "resume_text": "Candidate with 1 year of reporting experience using Excel and Data Visualization. Maintained static HTML portfolio webpage and CSV summary sheets.",
            "skills": ["Excel", "Data Visualization"],
            "experience_years": 1,
            "projects": ["static HTML portfolio webpage"],
        },
        # Pair G4 (J008 - Strong Data Engineer Hire)
        {
            "candidate_id": "C151",
            "resume_text": "Candidate with 3 years of data engineering experience in Python, SQL, Spark, Airflow, and ETL. Built streaming ETL data pipeline and automated data quality framework.",
            "skills": ["Python", "SQL", "Spark", "Airflow", "ETL"],
            "experience_years": 3,
            "projects": ["streaming ETL data pipeline", "automated data quality framework"],
        },
        {
            "candidate_id": "C152",
            "resume_text": "Candidate with 3 years of data platform engineering with Python, SQL, Spark, Airflow, and ETL. Led cloud data warehouse migration and streaming ETL data pipeline.",
            "skills": ["Python", "SQL", "Spark", "Airflow", "ETL"],
            "experience_years": 3,
            "projects": ["cloud data warehouse migration", "streaming ETL data pipeline"],
        },
        # Pair G5 (J005 - Borderline Cloud DevOps Hold)
        {
            "candidate_id": "C153",
            "resume_text": "Candidate with 2 years of cloud operations using AWS, Docker, and CI/CD. Managed single-node Docker Compose deployment setup without Kubernetes or Terraform.",
            "skills": ["AWS", "Docker", "CI/CD"],
            "experience_years": 2,
            "projects": ["single-node Docker Compose deployment setup"],
        },
        {
            "candidate_id": "C154",
            "resume_text": "Candidate with 2 years of infrastructure support using AWS, Docker, and CI/CD. Automated server deployments via shell scripts, lacking Kubernetes and Terraform.",
            "skills": ["AWS", "Docker", "CI/CD"],
            "experience_years": 2,
            "projects": ["shell script for server backups"],
        },
        # E11 (C155): Easy Hire (J006)
        {
            "candidate_id": "C155",
            "resume_text": "Candidate with 4 years of full stack engineering in TypeScript, React, Node.js, SQL, and REST APIs. Built SaaS team collaboration web app and interactive analytics web portal.",
            "skills": ["TypeScript", "React", "Node.js", "SQL", "REST APIs"],
            "experience_years": 4,
            "projects": ["SaaS team collaboration web app", "interactive analytics web portal"],
        },
        # E12 (C156): Easy Reject (J007)
        {
            "candidate_id": "C156",
            "resume_text": "Candidate with 1 year of frontend UI styling experience using React and TypeScript. Built brochure landing pages with no security or SIEM background.",
            "skills": ["React", "TypeScript"],
            "experience_years": 1,
            "projects": ["static landing page design"],
        },
        # E13 (C157): Difficult valid 0-year entry-level (J004 Junior Data Analyst)
        {
            "candidate_id": "C157",
            "resume_text": "Candidate with 0 years (entry-level) of industry experience but strong academic mastery of SQL, Python, Excel, Data Visualization, and Statistics. Built executive sales KPI reporting dashboard and cohort retention analysis.",
            "skills": ["SQL", "Python", "Excel", "Data Visualization", "Statistics"],
            "experience_years": 0,
            "projects": ["sales KPI reporting dashboard", "cohort retention analysis"],
        },
        # E14 (C158): Missing experience_years = None
        {
            "candidate_id": "C158",
            "resume_text": "Candidate with applied Python, ML, Statistics, and SQL experience building customer churn prediction model.",
            "skills": ["Python", "ML", "Statistics", "SQL"],
            "experience_years": None,
            "projects": ["customer churn prediction model"],
        },
        # E15 (C159): Empty skills = []
        {
            "candidate_id": "C159",
            "resume_text": "Candidate with 3 years of backend web development experience delivering APIs and services.",
            "skills": [],
            "experience_years": 3,
            "projects": ["scalable microservice backend"],
        },
        # E16 (C160): Empty resume_text = ""
        {
            "candidate_id": "C160",
            "resume_text": "",
            "skills": ["Python", "PyTorch", "ML", "Docker"],
            "experience_years": 3,
            "projects": ["real-time neural model serving"],
        },
    ]

    borderline_candidate_ids.extend(["C147", "C148", "C153", "C154"])
    zero_experience_candidate_ids.append("C157")
    missing_info_candidate_ids.extend(["C158", "C159", "C160"])

    for spec in eval_specs:
        candidates.append(sanitize_candidate_record(spec))

    notes = {
        "train_candidate_ids": [f"C{i:03d}" for i in range(1, 117)],
        "test_candidate_ids": [f"C{i:03d}" for i in range(117, 145)],
        "eval_candidate_ids": [f"C{i:03d}" for i in range(145, 161)],
        "noisy_candidate_ids": sorted(set(noisy_candidate_ids)),
        "borderline_candidate_ids": sorted(set(borderline_candidate_ids)),
        "zero_experience_candidate_ids": sorted(set(zero_experience_candidate_ids)),
        "missing_info_candidate_ids": sorted(set(missing_info_candidate_ids)),
    }
    return candidates, notes


def _compute_all_project_similarities(
    candidates: List[Dict[str, Any]],
    roles: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], float]:
    """Precompute exact all-MiniLM-L6-v2 max cosine similarities for candidate-role pairs."""
    model = load_embedding_model()
    unique_texts = sorted(
        {
            p.strip()
            for c in candidates
            for p in (c.get("projects") or [])
            if p and p.strip()
        }
        | {
            p.strip()
            for r in roles
            for p in (r.get("preferred_projects") or [])
            if p and p.strip()
        }
    )
    vectors = embed_texts(unique_texts, model=model)
    vec_map = {txt: vectors[i] for i, txt in enumerate(unique_texts)}

    sim_lookup: Dict[Tuple[str, str], float] = {}
    for c in candidates:
        c_projs = [p.strip() for p in (c.get("projects") or []) if p and p.strip()]
        for r in roles:
            r_projs = [p.strip() for p in (r.get("preferred_projects") or []) if p and p.strip()]
            if not c_projs or not r_projs:
                sim_lookup[(c["candidate_id"], r["role_id"])] = 0.0
                continue
            c_mat = np.stack([vec_map[p] for p in c_projs])
            r_mat = np.stack([vec_map[p] for p in r_projs])
            best = float(np.max(np.matmul(c_mat, r_mat.T)))
            sim_lookup[(c["candidate_id"], r["role_id"])] = round(float(np.clip(best, -1.0, 1.0)), 4)
    return sim_lookup


def _assign_fit_label(
    skill_match_ratio: float,
    experience_gap: float,
    project_similarity: float,
    noise: float,
) -> Tuple[str, float]:
    """Combine all 3 features + controlled noise so no label copies one column."""
    exp_norm = float(np.clip((experience_gap + 3.0) / 6.0, 0.0, 1.0))
    sim_norm = float(np.clip((project_similarity - 0.1) / 0.8, 0.0, 1.0))
    composite = 0.46 * skill_match_ratio + 0.27 * exp_norm + 0.27 * sim_norm + noise

    if composite >= 0.78:
        return "Strong Fit", composite
    if composite >= 0.62:
        return "Moderate Fit", composite
    if composite >= 0.46:
        return "Borderline", composite
    if composite >= 0.30:
        return "Weak Fit", composite
    return "Mismatch", composite


def generate_fit_train(
    candidates: List[Dict[str, Any]],
    roles: List[Dict[str, Any]],
    split_notes: Dict[str, Any],
    sim_lookup: Dict[Tuple[str, str], float],
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Generate 350 balanced fit_train.csv rows (70/class: 56 train + 14 test)."""
    cand_map = {c["candidate_id"]: c for c in candidates}
    train_ids = split_notes["train_candidate_ids"]
    test_ids = split_notes["test_candidate_ids"]

    def build_pool(id_list: List[str]) -> pd.DataFrame:
        rows = []
        for cid in id_list:
            cand = cand_map[cid]
            if not cand.get("skills") or cand.get("experience_years") is None:
                continue
            c_skills = set(cand["skills"])
            for role in roles:
                req = role["required_skills"]
                skill_ratio = round(len(c_skills & set(req)) / len(req), 4)
                exp_gap = float(cand["experience_years"] - role["min_experience"])
                proj_sim = sim_lookup[(cid, role["role_id"])]
                noise = float(rng.normal(0.0, 0.035))
                fit_label, composite = _assign_fit_label(skill_ratio, exp_gap, proj_sim, noise)
                rows.append(
                    {
                        "candidate_id": cid,
                        "job_id": role["role_id"],
                        "skill_match_ratio": skill_ratio,
                        "experience_gap": exp_gap,
                        "project_similarity": proj_sim,
                        "fit_label": fit_label,
                        "_composite": composite,
                        "_noise": noise,
                    }
                )
        return pd.DataFrame(rows)

    train_pool = build_pool(train_ids)
    test_pool = build_pool(test_ids)

    def sample_balanced(pool: pd.DataFrame, per_class: int) -> pd.DataFrame:
        chosen_frames = []
        for cls in FIT_CLASSES:
            sub = pool[pool["fit_label"] == cls]
            if len(sub) < per_class:
                raise ValueError(
                    f"Insufficient pairs for class '{cls}': found {len(sub)}, need {per_class}"
                )
            # Prefer diversity across candidate_ids
            sub_shuffled = sub.sample(frac=1.0, random_state=int(rng.integers(1, 10000)))
            selected_indices = []
            seen_cands = set()
            for idx, row in sub_shuffled.iterrows():
                if row["candidate_id"] not in seen_cands:
                    selected_indices.append(idx)
                    seen_cands.add(row["candidate_id"])
                if len(selected_indices) == per_class:
                    break
            if len(selected_indices) < per_class:
                remaining = [i for i in sub_shuffled.index if i not in selected_indices]
                selected_indices.extend(remaining[: per_class - len(selected_indices)])
            chosen_frames.append(sub.loc[selected_indices])
        return pd.concat(chosen_frames, ignore_index=True)

    train_df = sample_balanced(train_pool, 56)
    test_df = sample_balanced(test_pool, 14)

    # Inject 10 documented noisy/borderline label flips inside train_df? No: preserve exact 56/class
    # Instead, explicitly tag borderline/noisy pairs whose noise shifted near boundaries
    combined = pd.concat([train_df, test_df], ignore_index=True)
    noisy_rows = []
    for idx, row in combined.iterrows():
        if abs(row["_noise"]) >= 0.045 or row["fit_label"] == "Borderline":
            noisy_rows.append(
                {
                    "row_index": int(idx),
                    "candidate_id": row["candidate_id"],
                    "job_id": row["job_id"],
                    "fit_label": row["fit_label"],
                    "tag": "borderline" if row["fit_label"] == "Borderline" else "noisy_composite",
                }
            )

    final_df = combined[
        [
            "candidate_id",
            "job_id",
            "skill_match_ratio",
            "experience_gap",
            "project_similarity",
            "fit_label",
        ]
    ].copy()
    return final_df, noisy_rows


def generate_interview_feedback(
    fit_df: pd.DataFrame,
    split_notes: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Generate 350 balanced interview_feedback.csv rows aligned to fit_train pairs.

    Decision balance: 117 Hire, 117 Hold, 116 Reject (Train: 94/93/93, Test: 23/24/23).
    Note: Day 1 sets provisional fit_probability in [0, 1]; Day 2 replaces training
    fit_probability values with strict candidate-grouped 5-fold OOF LR predictions.
    """
    train_set = set(split_notes["train_candidate_ids"])
    fit_prior_map = {
        "Strong Fit": 0.88,
        "Moderate Fit": 0.71,
        "Borderline": 0.46,
        "Weak Fit": 0.22,
        "Mismatch": 0.08,
    }

    def assign_split_feedback(sub_df: pd.DataFrame, quotas: Dict[str, int]) -> pd.DataFrame:
        work = sub_df.copy()
        work["_base_prob"] = work["fit_label"].map(fit_prior_map)
        work["_rank_score"] = (
            work["_base_prob"]
            + 0.15 * work["skill_match_ratio"]
            + rng.normal(0.0, 0.09, size=len(work))
        )
        work = work.sort_values("_rank_score", ascending=False).reset_index(drop=True)

        n_hire = quotas["Hire"]
        n_hold = quotas["Hold"]
        decisions = (
            ["Hire"] * n_hire
            + ["Hold"] * n_hold
            + ["Reject"] * (len(work) - n_hire - n_hold)
        )
        work["decision"] = decisions

        # Swap a few borderline pairs between adjacent classes to inject realistic non-linear noise
        noisy_indices = [n_hire - 2, n_hire + 1, n_hire + n_hold - 2, n_hire + n_hold + 1]
        for i in range(0, len(noisy_indices) - 1, 2):
            a, b = noisy_indices[i], noisy_indices[i + 1]
            if 0 <= a < len(work) and 0 <= b < len(work):
                work.loc[a, "decision"], work.loc[b, "decision"] = (
                    work.loc[b, "decision"],
                    work.loc[a, "decision"],
                )

        rows = []
        for idx, r in work.iterrows():
            dec = r["decision"]
            prov_prob = float(np.clip(r["_base_prob"] + rng.normal(0.0, 0.06), 0.02, 0.98))
            if dec == "Hire":
                # Mix high-score Hire and strong-fit moderate-score Hire
                if prov_prob >= 0.72 and rng.random() < 0.35:
                    ps, comm, td = int(rng.integers(3, 5)), int(rng.integers(4, 6)), int(rng.integers(3, 5))
                else:
                    ps, comm, td = int(rng.integers(4, 6)), int(rng.integers(3, 6)), int(rng.integers(4, 6))
            elif dec == "Hold":
                # Include high-interview + weak-fit Hold and moderate-interview Hold
                if prov_prob < 0.45 and rng.random() < 0.30:
                    ps, comm, td = int(rng.integers(4, 6)), int(rng.integers(4, 6)), int(rng.integers(3, 5))
                else:
                    ps, comm, td = int(rng.integers(2, 5)), int(rng.integers(2, 5)), int(rng.integers(2, 5))
            else:  # Reject
                ps, comm, td = int(rng.integers(1, 3)), int(rng.integers(1, 4)), int(rng.integers(1, 3))

            rows.append(
                {
                    "candidate_id": r["candidate_id"],
                    "job_id": r["job_id"],
                    "problem_solving": ps,
                    "communication": comm,
                    "technical_depth": td,
                    "fit_probability": round(prov_prob, 4),
                    "decision": dec,
                }
            )
        return pd.DataFrame(rows)

    train_sub = fit_df[fit_df["candidate_id"].isin(train_set)]
    test_sub = fit_df[~fit_df["candidate_id"].isin(train_set)]

    train_fb = assign_split_feedback(train_sub, {"Hire": 94, "Hold": 93, "Reject": 93})
    test_fb = assign_split_feedback(test_sub, {"Hire": 23, "Hold": 24, "Reject": 23})
    combined = pd.concat([train_fb, test_fb], ignore_index=True)

    noisy_rows = [
        {
            "row_index": int(idx),
            "candidate_id": row["candidate_id"],
            "job_id": row["job_id"],
            "decision": row["decision"],
            "note": "Cross-signal or borderline interview/fit combination",
        }
        for idx, row in combined.iterrows()
        if (row["decision"] == "Hold")
        or (row["decision"] == "Hire" and row["fit_probability"] < 0.5)
        or (row["decision"] == "Reject" and row["fit_probability"] > 0.55)
    ][:25]

    return combined, noisy_rows


def generate_eval_cases() -> List[Dict[str, Any]]:
    """Define 16 manual evaluation cases (including 5 similar pairs & edge cases) up front."""
    return [
        # Pair G1
        {
            "case_id": "E01",
            "record_id": "C145",
            "difficulty": "easy",
            "job_id": "J001",
            "expected_decision": "Hire",
            "similar_group": "G1",
            "why": "Matches 5/5 Data Scientist skills, 4 years experience (+2 gap), strong ML projects.",
        },
        {
            "case_id": "E02",
            "record_id": "C146",
            "difficulty": "easy",
            "job_id": "J001",
            "expected_decision": "Hire",
            "similar_group": "G1",
            "why": "Similar profile to C145: 5/5 Data Scientist skills, 4 years experience, strong churn/fraud ML projects.",
        },
        # Pair G2
        {
            "case_id": "E03",
            "record_id": "C147",
            "difficulty": "borderline",
            "job_id": "J002",
            "expected_decision": "Hold",
            "similar_group": "G2",
            "why": "Matches 3/5 Backend Python skills; missing FastAPI and Docker production depth.",
        },
        {
            "case_id": "E04",
            "record_id": "C148",
            "difficulty": "borderline",
            "job_id": "J002",
            "expected_decision": "Hold",
            "similar_group": "G2",
            "why": "Similar profile to C147: 3/5 Backend Python skills; lacks FastAPI and Docker experience.",
        },
        # Pair G3
        {
            "case_id": "E05",
            "record_id": "C149",
            "difficulty": "easy",
            "job_id": "J003",
            "expected_decision": "Reject",
            "similar_group": "G3",
            "why": "0/5 ML Engineer required skills, 1 year experience (-2 gap), unrelated static HTML project.",
        },
        {
            "case_id": "E06",
            "record_id": "C150",
            "difficulty": "easy",
            "job_id": "J003",
            "expected_decision": "Reject",
            "similar_group": "G3",
            "why": "Similar profile to C149: 0/5 ML Engineer skills, 1 year experience, unrelated reporting project.",
        },
        # Pair G4
        {
            "case_id": "E07",
            "record_id": "C151",
            "difficulty": "easy",
            "job_id": "J008",
            "expected_decision": "Hire",
            "similar_group": "G4",
            "why": "Matches 5/5 Data Engineer skills, 3 years experience (+1 gap), streaming ETL and data quality projects.",
        },
        {
            "case_id": "E08",
            "record_id": "C152",
            "difficulty": "easy",
            "job_id": "J008",
            "expected_decision": "Hire",
            "similar_group": "G4",
            "why": "Similar profile to C151: 5/5 Data Engineer skills, 3 years experience, warehouse migration and ETL.",
        },
        # Pair G5
        {
            "case_id": "E09",
            "record_id": "C153",
            "difficulty": "borderline",
            "job_id": "J005",
            "expected_decision": "Hold",
            "similar_group": "G5",
            "why": "Matches 3/5 Cloud DevOps skills and 2 years (-1 gap); missing Kubernetes and Terraform.",
        },
        {
            "case_id": "E10",
            "record_id": "C154",
            "difficulty": "borderline",
            "job_id": "J005",
            "expected_decision": "Hold",
            "similar_group": "G5",
            "why": "Similar profile to C153: 3/5 Cloud DevOps skills and 2 years (-1 gap); missing Kubernetes and Terraform.",
        },
        # Standalone & Edge Cases
        {
            "case_id": "E11",
            "record_id": "C155",
            "difficulty": "easy",
            "job_id": "J006",
            "expected_decision": "Hire",
            "similar_group": "",
            "why": "Matches 5/5 Full Stack Developer skills, 4 years experience (+2 gap), strong SaaS web apps.",
        },
        {
            "case_id": "E12",
            "record_id": "C156",
            "difficulty": "easy",
            "job_id": "J007",
            "expected_decision": "Reject",
            "similar_group": "",
            "why": "Frontend UI background with 0/5 Cybersecurity Analyst skills and unrelated landing page project.",
        },
        {
            "case_id": "E13",
            "record_id": "C157",
            "difficulty": "difficult",
            "job_id": "J004",
            "expected_decision": "Hire",
            "similar_group": "",
            "why": "Valid 0 years experience (min_experience=0 -> gap 0), 5/5 Junior Data Analyst skills, strong KPI projects.",
        },
        {
            "case_id": "E14",
            "record_id": "C158",
            "difficulty": "difficult",
            "job_id": "J001",
            "expected_decision": "Hold",
            "similar_group": "",
            "why": "experience_years is null (missing info) -> must skip scoring/interview, leave fit_level empty, and Hold.",
        },
        {
            "case_id": "E15",
            "record_id": "C159",
            "difficulty": "difficult",
            "job_id": "J002",
            "expected_decision": "Hold",
            "similar_group": "",
            "why": "skills list is empty (missing info) -> must skip scoring/interview, leave fit_level empty, and Hold.",
        },
        {
            "case_id": "E16",
            "record_id": "C160",
            "difficulty": "difficult",
            "job_id": "J003",
            "expected_decision": "Hold",
            "similar_group": "",
            "why": "resume_text is empty (missing info) -> must skip scoring/interview, leave fit_level empty, and Hold.",
        },
    ]


def generate_all_day1_data(overwrite: bool = False) -> Dict[str, Any]:
    """Generate all Phase 1 datasets into data/ without overwriting unless permitted."""
    ensure_directories()
    targets = [
        CANDIDATES_FILE,
        JOB_ROLES_FILE,
        FIT_TRAIN_FILE,
        INTERVIEW_FEEDBACK_FILE,
        EVAL_CASES_FILE,
    ]
    existing = [str(p) for p in targets if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing files without permission: {existing}"
        )

    rng = np.random.default_rng(RANDOM_SEED)
    roles = build_job_roles()
    candidates, split_notes = generate_candidates(roles, rng)
    sim_lookup = _compute_all_project_similarities(candidates, roles)
    fit_df, fit_noisy_rows = generate_fit_train(candidates, roles, split_notes, sim_lookup, rng)
    fb_df, fb_noisy_rows = generate_interview_feedback(fit_df, split_notes, rng)
    eval_cases = generate_eval_cases()

    CANDIDATES_FILE.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    JOB_ROLES_FILE.write_text(json.dumps(roles, indent=2), encoding="utf-8")
    fit_df.to_csv(FIT_TRAIN_FILE, index=False)
    fb_df.to_csv(INTERVIEW_FEEDBACK_FILE, index=False)
    EVAL_CASES_FILE.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")

    return {
        "files_generated": [str(p) for p in targets],
        "counts": {
            "candidates": len(candidates),
            "job_roles": len(roles),
            "fit_train_rows": len(fit_df),
            "fit_class_counts": fit_df["fit_label"].value_counts().to_dict(),
            "interview_feedback_rows": len(fb_df),
            "decision_class_counts": fb_df["decision"].value_counts().to_dict(),
            "eval_cases": len(eval_cases),
        },
        "split_notes": split_notes,
        "fit_noisy_rows": fit_noisy_rows,
        "fb_noisy_rows": fb_noisy_rows,
    }


if __name__ == "__main__":
    summary = generate_all_day1_data(overwrite=False)
    print(json.dumps(summary["counts"], indent=2))
