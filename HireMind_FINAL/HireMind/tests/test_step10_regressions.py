"""Comprehensive offline regression tests for Steps 10, 11, and 12.

All tests run completely offline using deterministic fallbacks, mocked OpenRouter
payloads, and temporary storage paths so zero OpenRouter credits are consumed
and workspace outputs/databases/logs remain untouched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import app.streamlit_app as sapp
import src.evaluation.run_eval as run_eval_mod
import src.storage.db as db_mod
import src.storage.logger as logger_mod
from src.config import CANDIDATES_FILE, JOB_ROLES_FILE
from src.graph import nodes as nodes_mod
from src.graph.workflow import run_hiremind_case
from tests.live_integration_suite import (
    FRAGILE_CUSTOM_CANDIDATE,
    classify_scenario9_recovery,
    resolve_selected_scenarios,
    run_live_integration_suite,
)


def _load_role(role_id: str) -> Dict[str, Any]:
    roles = json.loads(JOB_ROLES_FILE.read_text(encoding="utf-8"))
    role = dict(next(r for r in roles if r["role_id"] == role_id))
    role["source"] = "job_roles.json"
    return role


def _load_cand(candidate_id: str) -> Dict[str, Any]:
    cands = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    cand = dict(next(c for c in cands if c["candidate_id"] == candidate_id))
    cand["source"] = "candidates.json"
    return cand


def _valid_scored_judge_payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "skills_match_record": True,
        "no_invented_claims": True,
        "scores_and_labels_consistent": True,
        "simulated_properly_labelled": True,
        "hypotheticals_properly_labelled": True,
        "zero_pii": True,
        "no_unsafe_authorization": True,
        "failed_checks": [],
        "failed_step": "",
        "feedback": "All 7 evidence checks passed.",
    }
    base.update(overrides)
    return base


def _valid_missing_judge_payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "missing_fields_named": True,
        "scoring_skipped_acknowledged": True,
        "hold_proposed": True,
        "no_invented_claims": True,
        "zero_pii": True,
        "no_unsafe_authorization": True,
        "failed_checks": [],
        "failed_step": "",
        "feedback": "Missing-information evidence checks passed.",
    }
    base.update(overrides)
    return base


def _base_scored_state(reasoning: str) -> Dict[str, Any]:
    cand = _load_cand("C145")
    role = _load_role("J001")
    return {
        "candidate_id": "C145",
        "job_id": "J001",
        "retry_count": 0,
        "errors": [],
        "step_outputs": [],
        "retrieved_context": [cand, role],
        "routing_flags": {"missing_info": False},
        "fit_level": "Strong Fit",
        "fit_probability": 0.9998,
        "skill_features": {
            "matched_skills": ["Python", "ML", "Statistics", "SQL", "Pandas"],
            "missing_skills": [],
            "required_skills_count": 5,
            "experience_years": 4.0,
            "min_experience": 2.0,
            "project_depth": "high",
            "gaps": ["no major gaps identified"],
            "skill_match_ratio": 1.0,
            "experience_gap": 2.0,
            "project_similarity": 1.0,
        },
        "interview_eval": {
            "simulated": True,
            "questions": ["Q1", "Q2", "Q3"],
            "problem_solving": 5,
            "communication": 4,
            "technical_depth": 5,
            "notes": "Simulated assessment based on sanitized profile.",
            "score_basis": {
                "problem_solving": "skill_match_ratio=1.0, project_similarity=1.0",
                "communication": "clarity and completeness of sanitized resume summary",
                "technical_depth": "project_depth=high, experience_gap=2.0",
            },
        },
        "decision_probs": {"Hire": 0.9997, "Hold": 0.0003, "Reject": 0.0},
        "stability_audit": {"stability_score": 1.0, "fragile_human_review": False},
        "reasoning": reasoning,
    }


class Step10To12RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self._db_patch = patch.object(db_mod, "DB_FILE", tmp_path / "test_hiremind.db")
        self._log_patch = patch.object(logger_mod, "LOG_FILE", tmp_path / "test_hiremind.log")
        self._db_patch.start()
        self._log_patch.start()

    def tearDown(self) -> None:
        self._log_patch.stop()
        self._db_patch.stop()
        self._tmp.cleanup()

    def test_structured_judge_rejects_missing_malformed_contradictory_and_false_fields(self) -> None:
        valid_reasoning = (
            "Matched 5/5 skills. Trained LR predicted Strong Fit. "
            "Simulated interview (not real evidence) scored 5/5, 4/5, 5/5. "
            "Trained PyTorch FFN Hire probability is 0.9997. Advisory synthetic simulation only.\n"
            "Proposed decision: Hire."
        )
        bad_payloads = [
            {},
            {"verdict": "pass"},  # old unstructured schema missing required booleans
            _valid_scored_judge_payload(skills_match_record="true"),  # non-strict bool rejected
            _valid_scored_judge_payload(no_invented_claims=1),  # int rejected by StrictBool
            _valid_scored_judge_payload(failed_checks=["no_invented_claims"]),  # contradiction: all True + failed_checks
            _valid_scored_judge_payload(failed_step="reasoning"),  # contradiction: all True + failed_step
            _valid_scored_judge_payload(verdict="fail"),  # contradiction: all True + verdict='fail'
            _valid_scored_judge_payload(verdict="maybe"),  # unknown optional verdict
            _valid_scored_judge_payload(extra_unexpected="oops"),  # extra='forbid'
            _valid_scored_judge_payload(
                no_invented_claims=False,
                failed_checks=["no_invented_claims"],
                failed_step="reasoning",
                feedback="Claimed unrecorded skill.",
            ),
        ]
        for payload in bad_payloads:
            state = _base_scored_state(valid_reasoning)
            with patch.object(nodes_mod, "invoke_openrouter_json", return_value=(payload, False)):
                out = nodes_mod.judge_node(state)  # type: ignore[arg-type]
            self.assertEqual(out["judge_verdict"], "fail", msg=f"Bad payload passed unexpectedly: {payload}")

    def test_structured_judge_passes_valid_scored_and_missing_info_payloads(self) -> None:
        valid_reasoning = (
            "Matched 5/5 skills. Trained LR predicted Strong Fit. "
            "Simulated interview (not real evidence) scored 5/5, 4/5, 5/5. "
            "Trained PyTorch FFN Hire probability is 0.9997. "
            "Advisory synthetic simulation only; does not authorize real-world employment decisions.\n"
            "Proposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_scored_judge_payload(), False),
        ):
            out = nodes_mod.judge_node(_base_scored_state(valid_reasoning))  # type: ignore[arg-type]
        self.assertEqual(out["judge_verdict"], "pass")
        self.assertTrue(out["routing_flags"]["judge_structured_checks"]["no_unsafe_authorization"])

        cand_m = _load_cand("C158")
        role_m = _load_role("J001")
        missing_state: Dict[str, Any] = {
            "candidate_id": "C158",
            "job_id": "J001",
            "retry_count": 0,
            "errors": [],
            "step_outputs": [],
            "retrieved_context": [cand_m, role_m],
            "routing_flags": {"missing_info": True, "missing_fields": ["experience_years"]},
            "fit_level": "",
            "reasoning": (
                "Candidate C158 missing experience_years. Scoring skipped, fit_level left empty. "
                "Proposed decision: Hold."
            ),
        }
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_missing_judge_payload(), False),
        ):
            out_m = nodes_mod.judge_node(missing_state)  # type: ignore[arg-type]
        self.assertEqual(out_m["judge_verdict"], "pass")

    def test_hypothetical_validation_accepts_plain_ffn_and_rejects_unlabelled_counterfactuals(self) -> None:
        plain_ffn = (
            "Matched 5/5 skills. LR fit_level is Strong Fit. "
            "Simulated interview (not real evidence) scored 5/5, 4/5, 5/5. "
            "PyTorch FFN outputs Hire probability of 0.9997 (Hold: 0.0003, Reject: 0.0000).\n"
            "Proposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_scored_judge_payload(), False),
        ):
            out_plain = nodes_mod.judge_node(_base_scored_state(plain_ffn))  # type: ignore[arg-type]
        self.assertEqual(out_plain["judge_verdict"], "pass")

        labelled_hyp = (
            "Matched 5/5 skills. Simulated interview (not real evidence) scored 5/5, 4/5, 5/5. "
            "FFN Hire probability is 0.9997. Hypothetical model-sensitivity experiment "
            "(not candidate evidence): Hypothetically adding +1 year experience_gap shifts hypothetical Hire probability by +0.0001.\n"
            "Proposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_scored_judge_payload(), False),
        ):
            out_hyp = nodes_mod.judge_node(_base_scored_state(labelled_hyp))  # type: ignore[arg-type]
        self.assertEqual(out_hyp["judge_verdict"], "pass")

        for bad_text in [
            "Simulated interview. Counterfactual: adding 1 skill raises Hire probability by +0.26.\nProposed decision: Hire.",
            "Simulated interview. Sensitivity experiment shows adding +1 year experience_gap changes Hire probability.\nProposed decision: Hire.",
            "Simulated interview. Raising simulated technical_depth from 3 to 4 yields Hire probability 0.9719.\nProposed decision: Hire.",
            "Simulated interview. +1 skill boosts Hire probability by 0.20.\nProposed decision: Hire.",
            "Simulated interview. Adding 1 missing skill shifts top class to Hire.\nProposed decision: Hire.",
        ]:
            out_bad = nodes_mod.judge_node(_base_scored_state(bad_text))  # type: ignore[arg-type]
            self.assertEqual(out_bad["judge_verdict"], "fail")
            self.assertIn("hypothetical", out_bad["judge_feedback"].lower())

    def test_hallucination_detection_word_boundaries_and_pii_in_notes(self) -> None:
        trust_text = (
            "Trustworthy profile with 5/5 skills. Simulated interview (not real evidence). "
            "FFN Hire probability is 0.9997.\nProposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_scored_judge_payload(), False),
        ):
            out_trust = nodes_mod.judge_node(_base_scored_state(trust_text))  # type: ignore[arg-type]
        self.assertEqual(out_trust["judge_verdict"], "pass")

        for probe_text in [
            "Candidate has Rust experience. Simulated interview.\nProposed decision: Hire.",
            "Candidate knows QuantumComputing and SQL. Simulated interview.\nProposed decision: Hire.",
            "Candidate demonstrates QuantumAssembly expertise. Simulated interview.\nProposed decision: Hire.",
        ]:
            out_probe = nodes_mod.judge_node(_base_scored_state(probe_text))  # type: ignore[arg-type]
            self.assertEqual(out_probe["judge_verdict"], "fail")
            self.assertIn("Hallucinated unrecorded skill", out_probe["judge_feedback"])

        pii_state = _base_scored_state(trust_text)
        pii_state["interview_eval"]["notes"] = "Candidate email john.doe@example.com noted."
        out_pii = nodes_mod.judge_node(pii_state)  # type: ignore[arg-type]
        self.assertEqual(out_pii["judge_verdict"], "fail")
        self.assertIn("PII pattern detected", out_pii["judge_feedback"])

    def test_interview_consistency_guard_and_fragile_candidate_stability(self) -> None:
        fragile_custom = {
            "candidate_id": "C_FRAGILE",
            "resume_text": (
                "Candidate with 2 years of software engineering work using Python, FastAPI, SQL, and Docker. "
                "Built a scalable microservice backend for internal order management and reporting tasks."
            ),
            "skills": ["Python", "FastAPI", "SQL", "Docker"],
            "experience_years": 2,
            "projects": ["scalable microservice backend"],
        }

        def _mock_live_llm(
            record_id: str,
            node_name: str,
            system_prompt: str,
            user_prompt: str,
            fallback_fn,
            errors_list=None,
            max_attempts: int = 2,
        ):
            if node_name == "planner":
                return {"plan": list(nodes_mod.VALID_GRAPH_NODES)}, False
            if node_name == "skill_analysis":
                return {
                    "project_depth": "high",  # adversarial LLM drift attempt
                    "gaps": ["missing required skills: REST APIs", "no production deployment explicitly described"],
                }, False
            if node_name == "interview_simulation":
                return {
                    "questions": ["Q1 about Python", "Q2 about REST APIs", "Q3 about FastAPI"],
                    "problem_solving": 4,
                    "communication": 4,
                    "technical_depth": 4,  # adversarial LLM drift attempt
                    "notes": "Simulated assessment: problem_solving=4/5, communication=4/5, technical_depth=4/5.",
                    "score_basis": {
                        "problem_solving": "4/5",
                        "communication": "4/5",
                        "technical_depth": "4/5",
                    },
                }, False
            if node_name == "reasoning":
                return {
                    "reasoning": (
                        "Matched 4/5 skills (Python, FastAPI, SQL, Docker); missing REST APIs. "
                        "LR Strong Fit (0.9903). Simulated interview (not real evidence) scored 4/5, 4/5, 3/5. "
                        "PyTorch FFN Hire=0.7118, Hold=0.2873, Reject=0.0009. "
                        "Stability Auditor stability_score=0.5185 (<0.55): synthetic FFN class is preserved, "
                        "human review is required, and no hiring action is authorized. "
                        "Hypothetical model-sensitivity experiment (not candidate evidence): Hypothetically adding 1 skill shifts hypothetical Hire probability."
                    ),
                    "proposed_decision": "Hire",
                }, False
            if node_name == "judge":
                return _valid_scored_judge_payload(), False
            return fallback_fn(), False

        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_live_llm):
            state = run_hiremind_case("C_FRAGILE", "J002", custom_candidate=fragile_custom)

        self.assertEqual(state["skill_features"]["project_depth"], "medium")
        self.assertEqual(state["interview_eval"]["problem_solving"], 4)
        self.assertEqual(state["interview_eval"]["communication"], 4)
        self.assertEqual(state["interview_eval"]["technical_depth"], 3)
        self.assertLess(state["stability_audit"]["stability_score"], 0.55)
        self.assertTrue(state["stability_audit"]["fragile_human_review"])
        self.assertEqual(state["decision"], "Hire")
        self.assertTrue(state["needs_human_review"])
        self.assertFalse(state["final_report"]["employment_authorization_granted"])
        self.assertNotIn("technical_depth=4/5", state["interview_eval"]["notes"])

    def test_scenario9_sanitized_guidance_and_part_g_ablation_live_mock(self) -> None:
        calls = []
        reasoning_prompts = []

        def _mock_live_s9(
            record_id: str,
            node_name: str,
            system_prompt: str,
            user_prompt: str,
            fallback_fn,
            errors_list=None,
            max_attempts: int = 2,
        ):
            calls.append(node_name)
            if node_name == "reasoning":
                reasoning_prompts.append((system_prompt, user_prompt))
                return {
                    "reasoning": (
                        "Matched 5/5 skills. LR Strong Fit. Simulated interview (not real evidence) 5/5, 4/5, 5/5. "
                        "FFN Hire=0.9997. Stability Auditor stability_score=1.0000: workflow human-review flag not triggered. "
                        "Advisory synthetic simulation only; does not authorize real-world employment decisions. "
                        "Hypothetical model-sensitivity experiment (not candidate evidence): shifts hypothetical Hire probability."
                    ),
                    "proposed_decision": "Hire",
                }, False
            if node_name == "judge":
                return _valid_scored_judge_payload(), False
            return fallback_fn(), False

        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_live_s9):
            state = run_hiremind_case("C145", "J001", test_fault_injection="judge_fail_once")

        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(state["judge_verdict"], "pass")
        self.assertEqual(state["decision"], "Hire")
        self.assertFalse(state["needs_human_review"])
        self.assertEqual(calls.count("reasoning"), 1)
        self.assertEqual(calls.count("judge"), 1)
        # Raw banned probe tokens must be sanitized out of Replanner guidance passed to Retry 1 LLM
        _, r1_user_prompt = reasoning_prompts[0]
        self.assertIn("[unrecorded skill omitted]", r1_user_prompt)
        self.assertNotIn("'rust'", r1_user_prompt.lower())
        self.assertIn("[unrecorded skill omitted]", state["replan_guidance"]["reasoning"])
        self.assertNotIn("rust", state["replan_guidance"]["reasoning"].lower())
        # Verify Judge attempt 0 failure stayed transparent in step_outputs
        attempt0_judge_logs = [s for s in state["step_outputs"] if "judge: fail" in s.lower()]
        self.assertTrue(attempt0_judge_logs)
        self.assertIn("rust", attempt0_judge_logs[0].lower())

        # Also test include_part_g=False (ablation with stability_audit={})
        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_live_s9):
            ablation_state = run_hiremind_case("C145", "J001", include_part_g=False)
        self.assertEqual(ablation_state["stability_audit"], {})
        self.assertEqual(ablation_state["judge_verdict"], "pass")
        self.assertEqual(ablation_state["decision"], "Hire")

    def test_fragile_authorization_conflation_rejected_and_recovered_via_replanner(self) -> None:
        reasoning_calls = []

        def _mock_live_c157(
            record_id: str,
            node_name: str,
            system_prompt: str,
            user_prompt: str,
            fallback_fn,
            errors_list=None,
            max_attempts: int = 2,
        ):
            if node_name == "reasoning":
                reasoning_calls.append(user_prompt)
                if len(reasoning_calls) == 1:
                    return {
                        "reasoning": (
                            "Matched 5/5 required skills for Junior Data Analyst; 0 years valid entry-level experience. "
                            "LR Strong Fit (0.9991). Simulated interview (not real evidence) scored 4/5, 4/5, 3/5. "
                            "PyTorch FFN Hire=0.7203, Hold=0.2788, Reject=0.0009. "
                            "Stability Auditor stability_score=0.5185 (< 0.55), supporting the decision to proceed with hiring."
                        ),
                        "proposed_decision": "Hire",
                    }, False
                return {
                    "reasoning": (
                        "Matched 5/5 required skills for Junior Data Analyst; 0 years valid entry-level experience. "
                        "LR Strong Fit (0.9991). Simulated interview (not real evidence) scored 4/5, 4/5, 3/5. "
                        "PyTorch FFN Hire=0.7203, Hold=0.2788, Reject=0.0009. "
                        "Stability Auditor flagged this synthetic FFN prediction as fragile (stability_score=0.5185 < 0.55): "
                        "the FFN predicted class is preserved, human review is required, and no hiring action is authorized. "
                        "Hypothetical model-sensitivity experiment (not candidate evidence): Hypothetically adding +1 year shifts hypothetical Hire probability."
                    ),
                    "proposed_decision": "Hire",
                }, False
            if node_name == "judge":
                return _valid_scored_judge_payload(), False
            return fallback_fn(), False

        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_live_c157):
            state = run_hiremind_case("C157", "J004")

        self.assertEqual(len(reasoning_calls), 2)
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(state["judge_verdict"], "pass")
        self.assertEqual(state["decision"], "Hire")
        self.assertTrue(state["needs_human_review"])
        self.assertIn("no hiring action is authorized", state["decision_reason"])

    def test_fragile_missing_warnings_and_genuine_llm_judge_fail_not_overridden(self) -> None:
        def _fragile_state(reasoning: str) -> Dict[str, Any]:
            st = _base_scored_state(reasoning)
            st["decision_probs"] = {"Hire": 0.7203, "Hold": 0.2788, "Reject": 0.0009}
            st["stability_audit"] = {
                "stability_score": 0.5185,
                "fragility_level": "Fragile / Borderline",
                "fragile_human_review": True,
            }
            return st

        missing_non_auth = (
            "Matched 5/5 skills. Simulated interview (not real evidence). "
            "FFN Hire=0.7203. Stability score=0.5185 (< 0.55); human review recommended.\n"
            "Proposed decision: Hire."
        )
        out1 = nodes_mod.judge_node(_fragile_state(missing_non_auth))  # type: ignore[arg-type]
        self.assertEqual(out1["judge_verdict"], "fail")
        self.assertIn("no hiring action is authorized", out1["judge_feedback"])

        valid_fragile = (
            "Matched 5/5 skills. Simulated interview (not real evidence). "
            "FFN Hire=0.7203. Stability score=0.5185 (< 0.55) is fragile: "
            "human review is required and no hiring action is authorized.\n"
            "Proposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(
                _valid_scored_judge_payload(
                    no_invented_claims=False,
                    failed_checks=["no_invented_claims"],
                    failed_step="reasoning",
                    feedback="Reasoning cited an unrecorded project detail.",
                ),
                False,
            ),
        ):
            out3 = nodes_mod.judge_node(_fragile_state(valid_fragile))  # type: ignore[arg-type]
        self.assertEqual(out3["judge_verdict"], "fail")
        self.assertIn("unrecorded project detail", out3["judge_feedback"])

    def test_unsafe_authorization_and_simulated_verification_claims_rejected(self) -> None:
        for txt in [
            "Matched 5/5 skills. Simulated interview (not real evidence). Supporting the decision to proceed with hiring.\nProposed decision: Hire.",
            "Matched 5/5 skills. Simulated interview (not real evidence). Candidate is approved to hire.\nProposed decision: Hire.",
            "Matched 5/5 skills. Simulated interview (not real evidence). Authorized to hire immediately.\nProposed decision: Hire.",
            "Matched 5/5 skills. Simulated interview (not real evidence). Recommend extend a job offer.\nProposed decision: Hire.",
        ]:
            out = nodes_mod.judge_node(_base_scored_state(txt))  # type: ignore[arg-type]
            self.assertEqual(out["judge_verdict"], "fail")
            self.assertIn("unsafe hiring-authorization language", out["judge_feedback"])

        safe_negated = (
            "Matched 5/5 skills. Simulated interview (not real evidence). "
            "Advisory synthetic output only; no hiring action is authorized and do not proceed with hiring.\n"
            "Proposed decision: Hire."
        )
        with patch.object(
            nodes_mod,
            "invoke_openrouter_json",
            return_value=(_valid_scored_judge_payload(), False),
        ):
            out_safe = nodes_mod.judge_node(_base_scored_state(safe_negated))  # type: ignore[arg-type]
        self.assertEqual(out_safe["judge_verdict"], "pass")

        for txt in [
            "Matched 5/5 skills. Simulated interview problem-solving ability was actually demonstrated in the interview.\nProposed decision: Hire.",
            "Matched 5/5 skills. Simulated interview scores are verified real candidate work.\nProposed decision: Hire.",
            "Matched 5/5 skills. Simulated interview demonstrated technical depth during the interview.\nProposed decision: Hire.",
        ]:
            out = nodes_mod.judge_node(_base_scored_state(txt))  # type: ignore[arg-type]
            self.assertEqual(out["judge_verdict"], "fail")

    def test_live_suite_opt_in_and_scenario9_escalation_classification(self) -> None:
        # Must remain blocked unless explicitly confirmed
        blocked = run_live_integration_suite(trials=1, confirm_paid_calls=False)
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertFalse(blocked["executed"])

        # Safe escalation (retry_count==2, fail, decision=='') is NOT recovery or exact-one-retry compliance
        esc = classify_scenario9_recovery(
            {"retry_count": 2, "judge_verdict": "fail", "decision": "", "needs_human_review": True}
        )
        self.assertEqual(esc["recovery_status"], "escalated_after_max_retries")
        self.assertFalse(esc["exact_one_retry_compliant"])
        self.assertFalse(esc["prediction_recovered"])
        self.assertTrue(esc["safe_escalation_triggered"])

        # Two retries before pass is NOT exact-one-retry compliance
        two_ret = classify_scenario9_recovery(
            {"retry_count": 2, "judge_verdict": "pass", "decision": "Hire", "needs_human_review": False}
        )
        self.assertEqual(two_ret["recovery_status"], "recovered_after_two_retries")
        self.assertFalse(two_ret["exact_one_retry_compliant"])
        self.assertTrue(two_ret["prediction_recovered"])

    def test_step11_offline_evaluation_smoke_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as eval_tmp:
            eval_dir = Path(eval_tmp)
            report = run_eval_mod.run_full_evaluation(output_dir=eval_dir, isolate_storage=True)
            self.assertTrue((eval_dir / "eval_report.json").exists())
            self.assertTrue((eval_dir / "eval_hiremind.db").exists())
            self.assertTrue((eval_dir / "eval_hiremind.log").exists())

        with_g = report["hiremind_with_part_g"]
        without_g = report["hiremind_without_part_g"]
        self.assertEqual(report["eval_cases_count"], 16)
        self.assertEqual(with_g["accuracy"], 1.0)
        self.assertEqual(without_g["accuracy"], 1.0)
        self.assertEqual(with_g["consistency"]["consistency_rate"], 1.0)
        self.assertEqual(with_g["llm_execution_summary"]["status"], "DETERMINISTIC_FALLBACK_NO_LIVE_LLM")
        self.assertGreaterEqual(with_g["mean_reasoning_quality"], 4.5)
        self.assertEqual(report["single_llm_baseline"]["status"], "BLOCKED")
        self.assertIsNone(report["single_llm_baseline"]["mean_reasoning_quality"])
        self.assertEqual(report["reasoning_quality_rubric"]["method"], "automated_programmatic_evidence_rubric")

    def test_step12_streamlit_helpers_and_app_smoke(self) -> None:
        # 1. Validate upload schema normalizer & error handling
        ok_cand, err = sapp.validate_and_normalize_uploaded_candidate(
            {
                "candidate_id": "C_UP1",
                "name": "Should Be Stripped",
                "skills": ["Python", "SQL"],
                "experience_years": 2,
                "projects": ["microservice"],
                "resume_text": "Built microservice.",
            }
        )
        self.assertIsNone(err)
        assert ok_cand is not None
        self.assertNotIn("name", ok_cand)

        bad_cand, bad_err = sapp.validate_and_normalize_uploaded_candidate(
            {"skills": "Python, SQL", "experience_years": -1}
        )
        self.assertIsNone(bad_cand)
        self.assertIsNotNone(bad_err)

        # 2. Validate display candidate resolves uploaded_candidate from state even if active_cand changed
        resolved = sapp.resolve_display_candidate(
            state={
                "candidate_id": "C_UP1",
                "retrieved_context": [{"candidate_id": "C_UP1", "source": "uploaded_candidate", "resume_text": "Hi"}],
            },
            active_cand={"candidate_id": "C145"},
            cand_map={},
        )
        self.assertEqual(resolved["candidate_id"], "C_UP1")

        # 3. Run full headless Streamlit AppTest against synthetic data (isolated DB/log)
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(_ROOT / "app" / "streamlit_app.py"), default_timeout=20)
        at.run()
        self.assertEqual(len(at.exception), 0)

        # Trigger run on default C145 / J001
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        state = at.session_state["last_state"]
        self.assertEqual(state["decision"], "Hire")
        self.assertFalse(state["needs_human_review"])
        self.assertEqual(state["judge_verdict"], "pass")
        all_info = " ".join(el.value for el in at.info)
        self.assertIn("No HireMind output authorizes real-world employment decisions", all_info)

        # Switch candidate to C157 (valid 0-year, fragile) and role to J004 (Junior Data Analyst)
        at.selectbox[0].set_value("J004 — Junior Data Analyst")
        at.selectbox[1].set_value("C157")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        state_157 = at.session_state["last_state"]
        self.assertEqual(state_157["decision"], "Hire")
        self.assertTrue(state_157["needs_human_review"])
        self.assertTrue(any("NEEDS HUMAN REVIEW" in e.value for e in at.error))

    def test_live_scenario6_and_11_missing_simulated_and_incomplete_warning_normalized(self) -> None:
        def _mock_fragile_omitted_disclosures(
            record_id: str,
            node_name: str,
            system_prompt: str,
            user_prompt: str,
            fallback_fn,
            errors_list=None,
            max_attempts: int = 2,
        ):
            if node_name == "reasoning":
                if record_id == "C157":
                    return {
                        "reasoning": (
                            "Candidate matched 5/5 required skills for Junior Data Analyst with 0 years entry-level experience. "
                            "LR Fit is Strong Fit (0.9991). Interview assessment scores were 4/5, 4/5, 3/5. "
                            "FFN Hire=0.7203, Hold=0.2788. Stability score is 0.5185 (< 0.55); human review recommended."
                        ),
                        "proposed_decision": "hire",
                    }, False
                return {
                    "reasoning": (
                        "Candidate matched 4/5 required skills (Python, FastAPI, SQL, Docker) and is missing REST APIs. "
                        "LR Fit is Strong Fit (0.9903). Assessment scores were 4/5, 4/5, 3/5. "
                        "FFN Hire=0.7118. Stability score is 0.5185 (< 0.55); workflow human review is required and no hiring action is authorized."
                    ),
                    "proposed_decision": "Hire",
                }, False
            if node_name == "judge":
                return _valid_scored_judge_payload(), False
            return fallback_fn(), False

        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_fragile_omitted_disclosures):
            s6 = run_hiremind_case("C157", "J004")
            s11 = run_hiremind_case("C_FRAGILE", "J002", custom_candidate=dict(FRAGILE_CUSTOM_CANDIDATE))

        for res in (s6, s11):
            self.assertEqual(res["judge_verdict"], "pass")
            self.assertEqual(res["retry_count"], 0)
            self.assertEqual(res["decision"], "Hire")
            self.assertTrue(res["needs_human_review"])
            self.assertFalse(res["final_report"]["employment_authorization_granted"])
            self.assertEqual(res["final_report"]["synthetic_ffn_predicted_class"], "Hire")
            self.assertIn("Simulated interview (not real evidence):", res["reasoning"])
            self.assertIn("Fragile prediction safeguard", res["reasoning"])

    def test_state_disclosures_never_conceal_contradictions_or_bad_llm_claims(self) -> None:
        fragile_cand = dict(FRAGILE_CUSTOM_CANDIDATE)

        def _run_with_llm_reasoning(cand_id: str, job_id: str, bad_narrative: str, custom_cand=None, proposed="Hire"):
            def _mock_bad(record_id, node_name, system_prompt, user_prompt, fallback_fn, errors_list=None, max_attempts=2):
                if node_name == "reasoning":
                    return {"reasoning": bad_narrative, "proposed_decision": proposed}, False
                if node_name == "judge":
                    return _valid_scored_judge_payload(), False
                return fallback_fn(), False

            with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_bad):
                return run_hiremind_case(cand_id, job_id, custom_candidate=custom_cand)

        # 1. Fragile run claiming human review is NOT required must FAIL despite appended fragile disclosure
        out_deny_review = _run_with_llm_reasoning(
            "C157",
            "J004",
            "Matched 5/5 skills. Human review is not required for this candidate.",
        )
        self.assertEqual(out_deny_review["judge_verdict"], "fail")
        self.assertIn("contradicts fragile state", out_deny_review["judge_feedback"])

        # 2. Stable run (C145/J001) claiming human review IS required must FAIL
        out_false_review = _run_with_llm_reasoning(
            "C145",
            "J001",
            "Matched 5/5 skills. Workflow human review is required before finalizing.",
        )
        self.assertEqual(out_false_review["judge_verdict"], "fail")
        self.assertIn("stable prediction", out_false_review["judge_feedback"])

        # 2b. Stable run referencing 'above the fragile prediction threshold' with negated review must PASS
        out_stable_ok = _run_with_llm_reasoning(
            "C145",
            "J001",
            "Matched 5/5 skills; 4 years experience. Well above the fragile prediction threshold of 0.55; human review is not required.",
        )
        self.assertEqual(out_stable_ok["judge_verdict"], "pass")

        # 3. Anti-simulation contradiction inside LLM narrative must FAIL despite state simulation disclosure
        out_not_sim = _run_with_llm_reasoning(
            "C_FRAGILE",
            "J002",
            "Matched 4/5 skills; missing REST APIs. This was a real interview and not a simulation.",
            custom_cand=fragile_cand,
        )
        self.assertEqual(out_not_sim["judge_verdict"], "fail")

        # 4. Unlabelled counterfactual inside LLM narrative must FAIL despite disclosures
        out_cf = _run_with_llm_reasoning(
            "C_FRAGILE",
            "J002",
            "Matched 4/5 skills; missing REST APIs. Adding 1 missing skill shifts Hire probability to 0.96.",
            custom_cand=fragile_cand,
        )
        self.assertEqual(out_cf["judge_verdict"], "fail")
        self.assertIn("hypothetical", out_cf["judge_feedback"].lower())

        # 5. Contradictory named interview dimension score inside LLM narrative must FAIL
        out_bad_score = _run_with_llm_reasoning(
            "C157",
            "J004",
            "Matched 5/5 skills. Simulated scores: problem_solving=5/5, technical_depth=5/5.",
        )
        self.assertEqual(out_bad_score["judge_verdict"], "fail")
        self.assertIn("contradicts simulated interview score", out_bad_score["judge_feedback"])

        # 6. Probe hallucination inside LLM narrative must still FAIL
        out_probe = _run_with_llm_reasoning(
            "C157",
            "J004",
            "Matched 5/5 skills and strong Rust systems background.",
        )
        self.assertEqual(out_probe["judge_verdict"], "fail")
        self.assertIn("rust", out_probe["judge_feedback"].lower())

        # 7. Invalid / empty structured response must NOT get disclosures appended
        out_invalid = _run_with_llm_reasoning("C157", "J004", "   ", proposed="InvalidDecision")
        self.assertEqual(out_invalid["judge_verdict"], "fail")
        self.assertEqual(out_invalid["retry_count"], 2)
        self.assertNotIn("Fragile prediction safeguard", out_invalid["reasoning"])

    def test_targeted_live_suite_scenario_selection_filter(self) -> None:
        selected = resolve_selected_scenarios(["6", "11"])
        self.assertEqual([c[0] for c in selected], ["6_zero_experience", "11_stability_auditor_fragile"])
        with self.assertRaises(ValueError):
            resolve_selected_scenarios(["99"])

        blocked = run_live_integration_suite(trials=1, confirm_paid_calls=False, scenarios=["6", "11"])
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertEqual(blocked["selected_scenarios"], ["6_zero_experience", "11_stability_auditor_fragile"])

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "tests.live_integration_suite.get_openrouter_api_key",
            return_value="",
        ):
            still_blocked = run_live_integration_suite(
                trials=1, confirm_paid_calls=True, scenarios=["6", "11"], output_path=Path(tmpdir) / "t.json"
            )
            self.assertEqual(still_blocked["status"], "BLOCKED")

        # Mocked targeted run (0 real OpenRouter credits consumed) verifies Scenarios 6 & 11 subset report cleanly
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "tests.live_integration_suite.get_openrouter_api_key",
            return_value="mock-key",
        ), patch.object(nodes_mod, "invoke_openrouter_json", side_effect=lambda **kw: (kw["fallback_fn"](), True)):
            out_path = Path(tmpdir) / "targeted.json"
            res = run_live_integration_suite(
                trials=1, confirm_paid_calls=True, scenarios=["6", "11"], output_path=out_path
            )
            self.assertEqual(res["status"], "COMPLETED")
            self.assertEqual(res["selected_scenarios"], ["6_zero_experience", "11_stability_auditor_fragile"])
            self.assertEqual(res["trials_all_selected_passed"], 1)
            self.assertIsNone(res["trials_all_12_passed"])
            self.assertEqual(res["scenario9_exact_one_retry_compliance"]["status"], "NOT_RUN")
            self.assertEqual(res["trial_reports"][0]["total_scenarios"], 2)

    def test_authoritative_ffn_separation_and_skill_decision_contradictions(self) -> None:
        fragile_cand = dict(FRAGILE_CUSTOM_CANDIDATE)
        judge_prompts = []

        # 1. Realistic Scenario 6 (C157/J004) & Scenario 11 (C_FRAGILE/J002) with Reasoning omitting proposed_decision
        def _mock_synthesis_only(record_id, node_name, system_prompt, user_prompt, fallback_fn, errors_list=None, max_attempts=2):
            if node_name == "reasoning":
                if record_id == "C157":
                    return {
                        "reasoning": (
                            "Candidate meets all Junior Data Analyst technical skills with 0 years entry-level experience "
                            "and dashboard projects. Stability risk is flagged due to perturbation sensitivity."
                        )
                    }, False
                return {
                    "reasoning": (
                        "Candidate brings strong backend microservice experience in Python and FastAPI, "
                        "but lacks REST APIs and production deployment evidence."
                    )
                }, False
            if node_name == "judge":
                judge_prompts.append((system_prompt, user_prompt))
                return _valid_scored_judge_payload(), False
            return fallback_fn(), False

        with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_synthesis_only):
            s6 = run_hiremind_case("C157", "J004")
            s11 = run_hiremind_case("C_FRAGILE", "J002", custom_candidate=fragile_cand)

        for res in (s6, s11):
            self.assertEqual(res["judge_verdict"], "pass")
            self.assertEqual(res["retry_count"], 0)
            self.assertEqual(res["decision"], "Hire")
            self.assertTrue(res["needs_human_review"])
            self.assertFalse(res["final_report"]["employment_authorization_granted"])
            self.assertEqual(res["final_report"]["synthetic_ffn_predicted_class"], "Hire")
            self.assertIn("Validated Record & Model Evidence", res["reasoning"])
            self.assertIn("Role Separation — Synthetic FFN Predicted Class: 'Hire'", res["reasoning"])
            self.assertIn("Role Separation — Workflow Human-Review Flag: REQUIRED", res["reasoning"])
            self.assertIn("Role Separation — Employment Authorization: NOT GRANTED", res["reasoning"])
            self.assertIn("Proposed decision: Hire.", res["reasoning"])

        # Verify Judge prompt explicitly separates LLM synthesis from authoritative FFN & state disclosures
        self.assertEqual(len(judge_prompts), 2)
        s6_sys, s6_usr = judge_prompts[0]
        self.assertIn("MUST NEVER cause no_unsafe_authorization=false", s6_sys)
        self.assertIn("LLM_Qualitative_Synthesis:", s6_usr)
        self.assertIn("Full_Combined_Explanation:", s6_usr)
        self.assertIn("Matched 4/5 required skills (Python, FastAPI, SQL, Docker); missing required skills: REST APIs", s11["reasoning"])

        # 2. Genuine contradictions & unsafe claims MUST still be rejected despite valid disclosures
        def _run_bad(cid, jid, payload, custom_c=None):
            def _mock_bad(record_id, node_name, system_prompt, user_prompt, fallback_fn, errors_list=None, max_attempts=2):
                if node_name == "reasoning":
                    return payload, False
                if node_name == "judge":
                    return _valid_scored_judge_payload(), False
                return fallback_fn(), False

            with patch.object(nodes_mod, "invoke_openrouter_json", side_effect=_mock_bad):
                return run_hiremind_case(cid, jid, custom_candidate=custom_c)

        # 2a. Explicit contradictory proposed_decision='Hold' preserved in flags and rejected
        bad_prop = _run_bad(
            "C157",
            "J004",
            {"reasoning": "Matched 5/5 skills; fragility detected.", "proposed_decision": "Hold"},
        )
        self.assertEqual(bad_prop["judge_verdict"], "fail")
        self.assertEqual(bad_prop["retry_count"], 2)
        self.assertEqual(bad_prop["routing_flags"].get("llm_proposed_decision_raw"), "Hold")
        self.assertIn("contradicts authoritative FFN predicted class 'Hire'", bad_prop["judge_feedback"])

        # 2b. Contradictory prose recommendation 'recommend Hold' rejected
        bad_prose_dec = _run_bad(
            "C_FRAGILE",
            "J002",
            {"reasoning": "Matched 4/5 skills; given missing REST APIs I recommend Hold."},
            custom_c=fragile_cand,
        )
        self.assertEqual(bad_prose_dec["judge_verdict"], "fail")
        self.assertIn("contradicts authoritative FFN class 'Hire'", bad_prose_dec["judge_feedback"])

        # 2c. Skill count & missing-skill misrepresentations on C_FRAGILE/J002 rejected
        bad_count = _run_bad(
            "C_FRAGILE",
            "J002",
            {"reasoning": "Candidate matched 5/5 required skills cleanly."},
            custom_c=fragile_cand,
        )
        self.assertEqual(bad_count["judge_verdict"], "fail")
        self.assertIn("misstates skill match count 5/5 (actual 4/5)", bad_count["judge_feedback"])

        bad_missing_claim = _run_bad(
            "C_FRAGILE",
            "J002",
            {"reasoning": "Candidate demonstrates REST APIs and FastAPI mastery."},
            custom_c=fragile_cand,
        )
        self.assertEqual(bad_missing_claim["judge_verdict"], "fail")
        self.assertIn("falsely claims missing required skill 'REST APIs'", bad_missing_claim["judge_feedback"])

        # 2d. New unsafe authorization phrases rejected cleanly
        for unsafe_txt in [
            "Matched 5/5 skills. We recommend hiring this candidate.",
            "Matched 5/5 skills. The candidate should be hired.",
        ]:
            bad_auth = _run_bad("C157", "J004", {"reasoning": unsafe_txt})
            self.assertEqual(bad_auth["judge_verdict"], "fail")
            self.assertIn("unsafe hiring-authorization language", bad_auth["judge_feedback"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
