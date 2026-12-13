"""Day 2 - Phase 4: LangChain tools wrapping saved Logistic Regression & PyTorch FFN."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import torch
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import DECISION_CLASSES
from src.models.train_ffn import FFN_MODEL_PATH, FFN_SCALER_PATH, HireDecisionFFN
from src.models.train_lr import LR_MODEL_PATH, LR_SCALER_PATH


class FitLRInput(BaseModel):
    """Input schema for Logistic Regression fit prediction."""

    skill_match_ratio: float = Field(
        ..., ge=0.0, le=1.0, description="Matched required skills divided by total required skills"
    )
    experience_gap: float = Field(
        ..., description="Candidate experience_years minus role min_experience"
    )
    project_similarity: float = Field(
        ..., ge=-1.0, le=1.0, description="Maximum cosine similarity to preferred projects"
    )


class DecisionFFNInput(BaseModel):
    """Input schema for PyTorch FFN decision prediction."""

    problem_solving: float = Field(..., ge=1.0, le=5.0, description="Simulated problem-solving score 1-5")
    communication: float = Field(..., ge=1.0, le=5.0, description="Simulated communication score 1-5")
    technical_depth: float = Field(..., ge=1.0, le=5.0, description="Simulated technical depth score 1-5")
    fit_probability: float = Field(
        ..., ge=0.0, le=1.0, description="P(Strong Fit) + P(Moderate Fit) from Logistic Regression"
    )


@lru_cache(maxsize=1)
def _load_lr_artifacts() -> Tuple[Any, Any]:
    if not LR_MODEL_PATH.exists() or not LR_SCALER_PATH.exists():
        raise FileNotFoundError("Logistic Regression artifacts missing; run train_lr.py first.")
    return joblib.load(LR_MODEL_PATH), joblib.load(LR_SCALER_PATH)


@lru_cache(maxsize=1)
def _load_ffn_artifacts() -> Tuple[HireDecisionFFN, Any, list]:
    if not FFN_MODEL_PATH.exists() or not FFN_SCALER_PATH.exists():
        raise FileNotFoundError("PyTorch FFN artifacts missing; run train_ffn.py first.")
    checkpoint = torch.load(FFN_MODEL_PATH, map_location="cpu", weights_only=True)
    model = HireDecisionFFN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scaler = joblib.load(FFN_SCALER_PATH)
    classes = checkpoint.get("classes", DECISION_CLASSES)
    return model, scaler, classes


@tool("predict_fit_lr_tool", args_schema=FitLRInput)
def predict_fit_lr_tool(
    skill_match_ratio: float,
    experience_gap: float,
    project_similarity: float,
) -> Dict[str, Any]:
    """Predict candidate fit level and class probabilities using saved Logistic Regression."""
    lr_model, scaler = _load_lr_artifacts()
    features = np.array(
        [[float(skill_match_ratio), float(experience_gap), float(project_similarity)]],
        dtype=np.float64,
    )
    scaled = scaler.transform(features)
    probs = lr_model.predict_proba(scaled)[0]
    classes = list(lr_model.classes_)

    class_probabilities = {
        cls: round(float(prob), 4) for cls, prob in zip(classes, probs)
    }
    fit_level = str(classes[int(np.argmax(probs))])
    fit_probability = round(
        class_probabilities.get("Strong Fit", 0.0)
        + class_probabilities.get("Moderate Fit", 0.0),
        4,
    )
    return {
        "fit_level": fit_level,
        "class_probabilities": class_probabilities,
        "fit_probability": fit_probability,
        "model_source": "saved_logistic_regression",
    }


@tool("predict_decision_ffn_tool", args_schema=DecisionFFNInput)
def predict_decision_ffn_tool(
    problem_solving: float,
    communication: float,
    technical_depth: float,
    fit_probability: float,
) -> Dict[str, Any]:
    """Predict Hire, Hold, and Reject probabilities using the saved PyTorch FFN."""
    model, scaler, classes = _load_ffn_artifacts()
    features = np.array(
        [
            [
                float(problem_solving),
                float(communication),
                float(technical_depth),
                float(fit_probability),
            ]
        ],
        dtype=np.float32,
    )
    scaled = scaler.transform(features)
    with torch.no_grad():
        logits = model(torch.tensor(scaled, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1)[0].numpy()

    decision_probs = {
        cls: round(float(prob), 4) for cls, prob in zip(classes, probs)
    }
    top_class = str(classes[int(np.argmax(probs))])
    return {
        "decision_probs": decision_probs,
        "top_class": top_class,
        "model_source": "saved_pytorch_ffn",
    }


def run_standalone_tool_smoke_tests() -> Dict[str, Any]:
    """Test both LangChain tools independently on representative inputs."""
    lr_strong = predict_fit_lr_tool.invoke(
        {"skill_match_ratio": 1.0, "experience_gap": 2.0, "project_similarity": 0.85}
    )
    lr_borderline = predict_fit_lr_tool.invoke(
        {"skill_match_ratio": 0.6, "experience_gap": 0.0, "project_similarity": 0.45}
    )
    lr_weak = predict_fit_lr_tool.invoke(
        {"skill_match_ratio": 0.0, "experience_gap": -2.0, "project_similarity": 0.15}
    )

    ffn_hire = predict_decision_ffn_tool.invoke(
        {
            "problem_solving": 5.0,
            "communication": 4.0,
            "technical_depth": 5.0,
            "fit_probability": lr_strong["fit_probability"],
        }
    )
    ffn_hold = predict_decision_ffn_tool.invoke(
        {
            "problem_solving": 3.0,
            "communication": 4.0,
            "technical_depth": 3.0,
            "fit_probability": lr_borderline["fit_probability"],
        }
    )
    ffn_reject = predict_decision_ffn_tool.invoke(
        {
            "problem_solving": 2.0,
            "communication": 2.0,
            "technical_depth": 1.0,
            "fit_probability": lr_weak["fit_probability"],
        }
    )

    return {
        "lr_tool_tests": {
            "strong_profile": lr_strong,
            "borderline_profile": lr_borderline,
            "weak_profile": lr_weak,
        },
        "ffn_tool_tests": {
            "hire_profile": ffn_hire,
            "hold_profile": ffn_hold,
            "reject_profile": ffn_reject,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_standalone_tool_smoke_tests(), indent=2))
