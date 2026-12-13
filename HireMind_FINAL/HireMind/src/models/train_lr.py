"""Day 2 - Phase 1 & Phase 3: Logistic Regression Fit Predictor & 5-Fold OOF Generator."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    FIT_CLASSES,
    FIT_TRAIN_FILE,
    INTERVIEW_FEEDBACK_FILE,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TEST_SPLIT_IDS_FILE,
    ensure_directories,
)

LR_FEATURE_COLS = ["skill_match_ratio", "experience_gap", "project_similarity"]
LR_MODEL_PATH = ARTIFACTS_DIR / "logreg_fit.joblib"
LR_SCALER_PATH = ARTIFACTS_DIR / "lr_scaler.joblib"
INTERVIEW_OOF_FILE = ARTIFACTS_DIR / "interview_feedback_oof.csv"
LR_EVAL_REPORT_PATH = OUTPUTS_DIR / "lr_eval_report.json"


def skill_ratio_baseline_predict(skill_match_ratios: np.ndarray) -> List[str]:
    """Deterministic baseline using fixed thresholds on skill_match_ratio alone."""
    preds: List[str] = []
    for r in skill_match_ratios:
        if r >= 0.90:
            preds.append("Strong Fit")
        elif r >= 0.70:
            preds.append("Moderate Fit")
        elif r >= 0.50:
            preds.append("Borderline")
        elif r >= 0.30:
            preds.append("Weak Fit")
        else:
            preds.append("Mismatch")
    return preds


def _measure_inference_latency_and_memory(
    predict_fn,
    X_sample: np.ndarray,
    repeats: int = 200,
) -> Dict[str, float]:
    """Measure average inference latency (ms/sample) and peak Python memory (KB)."""
    # Warmup
    _ = predict_fn(X_sample)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = predict_fn(X_sample)
    elapsed_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_samples = repeats * len(X_sample)
    return {
        "avg_latency_ms_per_sample": round((elapsed_sec / total_samples) * 1000.0, 6),
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
        "measurement_method": (
            f"time.perf_counter() averaged over {repeats}x{len(X_sample)} predictions; "
            "tracemalloc peak traced memory during batch inference"
        ),
    }


def _evaluate_multiclass(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
) -> Dict[str, Any]:
    """Compute Accuracy, Macro/Weighted Precision, Recall, F1, per-class & Confusion Matrix."""
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(report[lbl]["precision"]), 4),
            "recall": round(float(report[lbl]["recall"]), 4),
            "f1_score": round(float(report[lbl]["f1-score"]), 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            4,
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
            4,
        ),
        "per_class": per_class,
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def train_and_evaluate_lr() -> Dict[str, Any]:
    """Train Logistic Regression, emit candidate-grouped 5-fold OOF probs, and benchmark."""
    ensure_directories()

    fit_df = pd.read_csv(FIT_TRAIN_FILE)
    fb_df = pd.read_csv(INTERVIEW_FEEDBACK_FILE)
    split_data = json.loads(TEST_SPLIT_IDS_FILE.read_text(encoding="utf-8"))

    train_cands = set(split_data["train_candidate_ids"])
    test_cands = set(split_data["test_candidate_ids"])
    eval_cands = set(split_data["eval_candidate_ids"])

    # Candidate-level isolation assertions
    assert train_cands.isdisjoint(test_cands), "Train and test candidates overlap!"
    assert train_cands.isdisjoint(eval_cands), "Train and eval candidates overlap!"
    assert set(fit_df["candidate_id"]).isdisjoint(eval_cands), "Eval candidates in fit_train.csv!"
    assert set(fb_df["candidate_id"]).isdisjoint(eval_cands), "Eval candidates in interview_feedback.csv!"

    train_idx = split_data["fit_train_row_indices"]["train"]
    test_idx = split_data["fit_train_row_indices"]["test"]

    train_df = fit_df.loc[train_idx].copy().reset_index(drop=True)
    test_df = fit_df.loc[test_idx].copy().reset_index(drop=True)

    assert set(train_df["candidate_id"]).issubset(train_cands)
    assert set(test_df["candidate_id"]).issubset(test_cands)

    X_train = train_df[LR_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = train_df["fit_label"].tolist()
    groups_train = train_df["candidate_id"].tolist()

    X_test = test_df[LR_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_test = test_df["fit_label"].tolist()

    # Phase 1.5 - 5-fold candidate-grouped Out-of-Fold fit_probability generation
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_fit_probs = np.zeros(len(train_df), dtype=np.float64)
    oof_covered = np.zeros(len(train_df), dtype=bool)
    fold_checks: List[Dict[str, Any]] = []

    for fold_id, (tr_pos, val_pos) in enumerate(sgkf.split(X_train, y_train, groups_train)):
        fold_tr_cands = {groups_train[i] for i in tr_pos}
        fold_val_cands = {groups_train[i] for i in val_pos}
        overlap = sorted(fold_tr_cands & fold_val_cands)
        assert not overlap, f"Candidate leakage across fold {fold_id}: {overlap}"

        fold_scaler = StandardScaler()
        X_tr_scaled = fold_scaler.fit_transform(X_train[tr_pos])
        X_val_scaled = fold_scaler.transform(X_train[val_pos])

        fold_lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
        fold_lr.fit(X_tr_scaled, [y_train[i] for i in tr_pos])
        probs = fold_lr.predict_proba(X_val_scaled)
        classes = list(fold_lr.classes_)
        strong_idx = classes.index("Strong Fit")
        mod_idx = classes.index("Moderate Fit")
        oof_fit_probs[val_pos] = probs[:, strong_idx] + probs[:, mod_idx]
        oof_covered[val_pos] = True

        fold_checks.append(
            {
                "fold": fold_id,
                "train_rows": int(len(tr_pos)),
                "val_rows": int(len(val_pos)),
                "train_candidates": len(fold_tr_cands),
                "val_candidates": len(fold_val_cands),
                "candidate_overlap": overlap,
            }
        )

    assert oof_covered.all(), "Not all training rows received an OOF fit_probability!"

    # Train final production Logistic Regression on training split ONLY
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    lr_model.fit(X_train_scaled, y_train)

    # Save trained LR model and scaler
    joblib.dump(lr_model, LR_MODEL_PATH)
    joblib.dump(scaler, LR_SCALER_PATH)

    # Build genuine OOF-enriched interview_feedback_oof.csv in artifacts/ (original Day 1 CSV untouched)
    oof_lookup = {
        (row["candidate_id"], row["job_id"]): float(oof_fit_probs[i])
        for i, row in train_df.iterrows()
    }
    test_probs_mat = lr_model.predict_proba(X_test_scaled)
    lr_classes = list(lr_model.classes_)
    strong_i = lr_classes.index("Strong Fit")
    mod_i = lr_classes.index("Moderate Fit")
    test_fit_probs = test_probs_mat[:, strong_i] + test_probs_mat[:, mod_i]
    test_lookup = {
        (row["candidate_id"], row["job_id"]): float(test_fit_probs[i])
        for i, row in test_df.iterrows()
    }

    fb_oof_df = fb_df.copy()
    fb_train_idx = set(split_data["interview_feedback_row_indices"]["train"])
    replaced_train_count = 0
    replaced_test_count = 0

    for idx, row in fb_oof_df.iterrows():
        key = (row["candidate_id"], row["job_id"])
        if idx in fb_train_idx:
            assert key in oof_lookup, f"Missing OOF LR prediction for train row {key}"
            fb_oof_df.at[idx, "fit_probability"] = round(oof_lookup[key], 6)
            replaced_train_count += 1
        else:
            assert key in test_lookup, f"Missing train-fitted LR prediction for test row {key}"
            fb_oof_df.at[idx, "fit_probability"] = round(test_lookup[key], 6)
            replaced_test_count += 1

    fb_oof_df.to_csv(INTERVIEW_OOF_FILE, index=False)

    # Phase 3 - Evaluate Logistic Regression vs. Skill-Ratio Baseline on held-out test set
    y_test_pred_lr = list(lr_model.predict(X_test_scaled))
    y_test_pred_base = skill_ratio_baseline_predict(test_df["skill_match_ratio"].to_numpy())

    lr_metrics = _evaluate_multiclass(y_test, y_test_pred_lr, FIT_CLASSES)
    base_metrics = _evaluate_multiclass(y_test, y_test_pred_base, FIT_CLASSES)

    lr_perf = _measure_inference_latency_and_memory(
        lambda x: lr_model.predict_proba(scaler.transform(x)),
        X_test,
    )
    lr_perf["artifact_size_bytes"] = LR_MODEL_PATH.stat().st_size + LR_SCALER_PATH.stat().st_size

    base_perf = _measure_inference_latency_and_memory(
        lambda x: skill_ratio_baseline_predict(x[:, 0]),
        X_test,
    )
    base_perf["artifact_size_bytes"] = 0

    summary = {
        "model": "LogisticRegression",
        "features": LR_FEATURE_COLS,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_class_counts": train_df["fit_label"].value_counts().to_dict(),
        "test_class_counts": test_df["fit_label"].value_counts().to_dict(),
        "oof_validation": {
            "n_splits": 5,
            "all_train_rows_covered": bool(oof_covered.all()),
            "max_candidate_overlap_across_folds": max(len(f["candidate_overlap"]) for f in fold_checks),
            "folds": fold_checks,
            "oof_rows_written_to_interview_train": replaced_train_count,
            "train_lr_rows_written_to_interview_test": replaced_test_count,
        },
        "artifacts": {
            "model_path": str(LR_MODEL_PATH),
            "scaler_path": str(LR_SCALER_PATH),
            "interview_oof_path": str(INTERVIEW_OOF_FILE),
        },
        "test_evaluation": {
            "logistic_regression": {**lr_metrics, **lr_perf},
            "skill_ratio_baseline": {**base_metrics, **base_perf},
        },
    }
    LR_EVAL_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_evaluate_lr()
    print(json.dumps(result, indent=2))
