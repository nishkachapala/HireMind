"""Day 2 runner: trains LR + OOF probs, trains PyTorch FFN, evaluates vs baselines, tests tools."""

from __future__ import annotations

import hashlib
import json

from src.config import (
    CANDIDATES_FILE,
    EVAL_CASES_FILE,
    FIT_TRAIN_FILE,
    INTERVIEW_FEEDBACK_FILE,
    JOB_ROLES_FILE,
)
from src.models.model_tools import run_standalone_tool_smoke_tests
from src.models.train_ffn import train_and_evaluate_ffn
from src.models.train_lr import train_and_evaluate_lr


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    day1_files = [
        CANDIDATES_FILE,
        JOB_ROLES_FILE,
        FIT_TRAIN_FILE,
        INTERVIEW_FEEDBACK_FILE,
        EVAL_CASES_FILE,
    ]
    hashes_before = {p.name: _sha256(p) for p in day1_files}

    print("=== DAY 2 PHASE 1 & 3A: LOGISTIC REGRESSION & 5-FOLD OOF ===")
    lr_res = train_and_evaluate_lr()
    print(json.dumps(lr_res, indent=2))

    print("\n=== DAY 2 PHASE 2 & 3B: PYTORCH FFN TRAINING & EVALUATION ===")
    ffn_res = train_and_evaluate_ffn()
    print(json.dumps(ffn_res, indent=2))

    print("\n=== DAY 2 PHASE 4: STANDALONE LANGCHAIN TOOL TESTS ===")
    tool_res = run_standalone_tool_smoke_tests()
    print(json.dumps(tool_res, indent=2))

    hashes_after = {p.name: _sha256(p) for p in day1_files}
    assert hashes_before == hashes_after, "Original Day 1 datasets were modified!"
    print("\n=== INTEGRITY CHECK: ALL DAY 1 DATASETS UNCHANGED (SHA-256 VERIFIED) ===")


if __name__ == "__main__":
    main()
