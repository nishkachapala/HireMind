"""Central configuration for HireMind paths, schemas, and model constants."""

from __future__ import annotations

import os
from pathlib import Path

# Detect Google Colab / Google Drive vs local workspace cleanly
_COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/HireMind")
_LOCAL_ROOT = Path(__file__).resolve().parent.parent

if os.environ.get("HIREMIND_ROOT"):
    PROJECT_ROOT = Path(os.environ["HIREMIND_ROOT"]).resolve()
elif _COLAB_DRIVE_ROOT.exists():
    PROJECT_ROOT = _COLAB_DRIVE_ROOT
else:
    PROJECT_ROOT = _LOCAL_ROOT

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FAISS_INDEX_DIR = ARTIFACTS_DIR / "faiss_candidates"

CANDIDATES_FILE = DATA_DIR / "candidates.json"
JOB_ROLES_FILE = DATA_DIR / "job_roles.json"
FIT_TRAIN_FILE = DATA_DIR / "fit_train.csv"
INTERVIEW_FEEDBACK_FILE = DATA_DIR / "interview_feedback.csv"
EVAL_CASES_FILE = DATA_DIR / "eval_cases.json"
TEST_SPLIT_IDS_FILE = DATA_DIR / "test_split_ids.json"
MANIFEST_FILE = DATA_DIR / "synthetic_data_manifest.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

FIT_CLASSES = [
    "Strong Fit",
    "Moderate Fit",
    "Borderline",
    "Weak Fit",
    "Mismatch",
]

DECISION_CLASSES = ["Hire", "Hold", "Reject"]

EVAL_DIFFICULTIES = ["easy", "borderline", "difficult"]

BANNED_PII_FIELDS = [
    "name",
    "gender",
    "age",
    "religion",
    "caste",
    "photo",
    "email",
    "phone",
    "address",
]

RANDOM_SEED = 42


def ensure_directories() -> None:
    """Create standard data, artifacts, and outputs directories if missing."""
    for directory in (DATA_DIR, ARTIFACTS_DIR, OUTPUTS_DIR, FAISS_INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
