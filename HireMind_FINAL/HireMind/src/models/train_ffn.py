"""Day 2 - Phase 2 & Phase 3: PyTorch FFN Hiring Decision Predictor."""

from __future__ import annotations

import copy
import json
import random
import time
import tracemalloc
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    DECISION_CLASSES,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TEST_SPLIT_IDS_FILE,
    ensure_directories,
)
from src.models.train_lr import INTERVIEW_OOF_FILE, _evaluate_multiclass

FFN_FEATURE_COLS = [
    "problem_solving",
    "communication",
    "technical_depth",
    "fit_probability",
]
FFN_MODEL_PATH = ARTIFACTS_DIR / "ffn_decision.pt"
FFN_SCALER_PATH = ARTIFACTS_DIR / "ffn_scaler.joblib"
FFN_EVAL_REPORT_PATH = OUTPUTS_DIR / "ffn_eval_report.json"


class HireDecisionFFN(nn.Module):
    """Feed Forward Neural Network: Linear(4,32)->ReLU->Dropout(0.15)->Linear(32,16)->ReLU->Linear(16,3)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def interview_score_baseline_predict(X_raw: np.ndarray) -> List[str]:
    """Deterministic baseline using fixed thresholds on mean interview score."""
    preds: List[str] = []
    for row in X_raw:
        avg_score = float(np.mean(row[:3]))
        if avg_score >= 4.0:
            preds.append("Hire")
        elif avg_score >= 2.67:
            preds.append("Hold")
        else:
            preds.append("Reject")
    return preds


def _set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _measure_ffn_latency_and_memory(
    model: HireDecisionFFN,
    scaler: StandardScaler,
    X_sample: np.ndarray,
    repeats: int = 200,
) -> Dict[str, Any]:
    """Measure average FFN inference latency (ms/sample) and memory usage."""
    model.eval()
    with torch.no_grad():
        _ = model(torch.tensor(scaler.transform(X_sample), dtype=torch.float32))

    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            scaled = scaler.transform(X_sample)
            logits = model(torch.tensor(scaled, dtype=torch.float32))
            _ = torch.softmax(logits, dim=-1).numpy()
    elapsed_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_samples = repeats * len(X_sample)
    return {
        "avg_latency_ms_per_sample": round((elapsed_sec / total_samples) * 1000.0, 6),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
        "param_memory_bytes": int(param_bytes),
        "artifact_size_bytes": int(
            FFN_MODEL_PATH.stat().st_size + FFN_SCALER_PATH.stat().st_size
        ),
        "measurement_method": (
            f"time.perf_counter() averaged over {repeats}x{len(X_sample)} predictions "
            "under torch.no_grad(); tracemalloc peak memory + model parameter bytes"
        ),
    }


def _measure_baseline_latency_and_memory(
    X_sample: np.ndarray,
    repeats: int = 200,
) -> Dict[str, Any]:
    """Measure baseline inference latency and peak memory."""
    _ = interview_score_baseline_predict(X_sample)
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = interview_score_baseline_predict(X_sample)
    elapsed_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_samples = repeats * len(X_sample)
    return {
        "avg_latency_ms_per_sample": round((elapsed_sec / total_samples) * 1000.0, 6),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
        "artifact_size_bytes": 0,
        "measurement_method": (
            f"time.perf_counter() averaged over {repeats}x{len(X_sample)} predictions; "
            "tracemalloc peak traced memory"
        ),
    }


def train_and_evaluate_ffn() -> Dict[str, Any]:
    """Train PyTorch FFN on OOF interview_feedback features and evaluate vs baseline."""
    ensure_directories()
    _set_seeds(RANDOM_SEED)

    if not INTERVIEW_OOF_FILE.exists():
        raise FileNotFoundError(
            f"OOF dataset not found at {INTERVIEW_OOF_FILE}. Run train_lr.py first."
        )

    fb_df = pd.read_csv(INTERVIEW_OOF_FILE)
    split_data = json.loads(TEST_SPLIT_IDS_FILE.read_text(encoding="utf-8"))

    train_cands = set(split_data["train_candidate_ids"])
    test_cands = set(split_data["test_candidate_ids"])
    eval_cands = set(split_data["eval_candidate_ids"])

    assert train_cands.isdisjoint(test_cands), "Train and test candidates overlap!"
    assert set(fb_df["candidate_id"]).isdisjoint(eval_cands), "Eval candidates leaked into FFN data!"

    train_idx = split_data["interview_feedback_row_indices"]["train"]
    test_idx = split_data["interview_feedback_row_indices"]["test"]

    train_df = fb_df.loc[train_idx].copy().reset_index(drop=True)
    test_df = fb_df.loc[test_idx].copy().reset_index(drop=True)

    assert set(train_df["candidate_id"]).issubset(train_cands)
    assert set(test_df["candidate_id"]).issubset(test_cands)

    class_to_idx = {cls: i for i, cls in enumerate(DECISION_CLASSES)}
    X_train_full = train_df[FFN_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train_full = np.array([class_to_idx[d] for d in train_df["decision"]], dtype=np.int64)
    groups_train = train_df["candidate_id"].tolist()

    X_test = test_df[FFN_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_test_labels = test_df["decision"].tolist()

    # Candidate-grouped internal train/val split ONLY within training candidates for early stopping
    sgkf = StratifiedGroupKFold(n_splits=5)
    inner_tr_pos, inner_val_pos = next(sgkf.split(X_train_full, y_train_full, groups_train))
    inner_tr_cands = {groups_train[i] for i in inner_tr_pos}
    inner_val_cands = {groups_train[i] for i in inner_val_pos}
    assert inner_tr_cands.isdisjoint(inner_val_cands), "Inner train/val candidate overlap!"

    # Fit scaler strictly on training rows (inner_tr_pos)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train_full[inner_tr_pos])
    X_val_scaled = scaler.transform(X_train_full[inner_val_pos])

    X_tr_tensor = torch.tensor(X_tr_scaled, dtype=torch.float32)
    y_tr_tensor = torch.tensor(y_train_full[inner_tr_pos], dtype=torch.long)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_train_full[inner_val_pos], dtype=torch.long)

    model = HireDecisionFFN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    max_epochs = 400
    patience = 30
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr_tensor)
        loss = criterion(logits, y_tr_tensor)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = float(criterion(val_logits, y_val_tensor).item())

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Save PyTorch state_dict checkpoint and scaler
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": DECISION_CLASSES,
            "feature_names": FFN_FEATURE_COLS,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "random_seed": RANDOM_SEED,
        },
        FFN_MODEL_PATH,
    )
    joblib.dump(scaler, FFN_SCALER_PATH)

    # Evaluate on held-out test split (never seen by scaler, early stopping, or weights)
    X_test_scaled = scaler.transform(X_test)
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test_scaled, dtype=torch.float32))
        test_probs = torch.softmax(test_logits, dim=-1).numpy()
    y_test_pred_ffn = [DECISION_CLASSES[int(i)] for i in np.argmax(test_probs, axis=1)]
    y_test_pred_base = interview_score_baseline_predict(X_test)

    ffn_metrics = _evaluate_multiclass(y_test_labels, y_test_pred_ffn, DECISION_CLASSES)
    base_metrics = _evaluate_multiclass(y_test_labels, y_test_pred_base, DECISION_CLASSES)

    ffn_perf = _measure_ffn_latency_and_memory(model, scaler, X_test)
    base_perf = _measure_baseline_latency_and_memory(X_test)

    summary = {
        "model": "HireDecisionFFN",
        "architecture": "Linear(4,32)->ReLU->Dropout(0.15)->Linear(32,16)->ReLU->Linear(16,3)",
        "features": FFN_FEATURE_COLS,
        "train_rows_total": len(train_df),
        "inner_train_rows": int(len(inner_tr_pos)),
        "inner_val_rows": int(len(inner_val_pos)),
        "test_rows": len(test_df),
        "train_class_counts": train_df["decision"].value_counts().to_dict(),
        "test_class_counts": test_df["decision"].value_counts().to_dict(),
        "early_stopping": {
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "patience": patience,
            "inner_train_val_candidate_overlap": 0,
        },
        "artifacts": {
            "model_path": str(FFN_MODEL_PATH),
            "scaler_path": str(FFN_SCALER_PATH),
        },
        "test_evaluation": {
            "pytorch_ffn": {**ffn_metrics, **ffn_perf},
            "interview_score_baseline": {**base_metrics, **base_perf},
        },
    }
    FFN_EVAL_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_evaluate_ffn()
    print(json.dumps(result, indent=2))
