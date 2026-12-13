"""Day 4 - Phase 1: Streamlit UI for HireMind – Autonomous Hiring Intelligence System."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import CANDIDATES_FILE, JOB_ROLES_FILE  # noqa: E402
from src.embeddings import sanitize_candidate_record  # noqa: E402
from src.graph.llm import get_openrouter_api_key  # noqa: E402
from src.graph.workflow import run_hiremind_case  # noqa: E402
from src.storage.db import fetch_hiring_results, fetch_reasoning_logs  # noqa: E402
from src.storage.logger import LOG_FILE  # noqa: E402

st.set_page_config(
    page_title="HireMind – Autonomous Hiring Intelligence System",
    layout="wide",
)

DECISION_COLORS = {
    "Hire": "#16a34a",
    "Hold": "#d97706",
    "Reject": "#dc2626",
    "": "#6b7280",
}


@st.cache_data
def load_records() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cands = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    roles = json.loads(JOB_ROLES_FILE.read_text(encoding="utf-8"))
    return cands, roles


def validate_and_normalize_uploaded_candidate(
    raw_obj: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate uploaded candidate JSON schema and strip PII safely."""
    if isinstance(raw_obj, list):
        if not raw_obj:
            return None, "Uploaded JSON list is empty."
        raw_obj = raw_obj[0]
    if not isinstance(raw_obj, dict):
        return None, "Uploaded JSON must represent a candidate object."

    sanitized = sanitize_candidate_record(raw_obj)
    cid = str(sanitized.get("candidate_id") or "C_UPLOAD").strip() or "C_UPLOAD"
    sanitized["candidate_id"] = cid

    skills = sanitized.get("skills")
    if skills is None:
        sanitized["skills"] = []
    elif not isinstance(skills, list) or not all(isinstance(s, str) for s in skills):
        return None, "Field 'skills' must be a list of strings (e.g. [\"Python\", \"SQL\"])."
    else:
        sanitized["skills"] = [s.strip() for s in skills if s.strip()]

    projects = sanitized.get("projects")
    if projects is None:
        sanitized["projects"] = []
    elif not isinstance(projects, list) or not all(isinstance(p, str) for p in projects):
        return None, "Field 'projects' must be a list of strings."
    else:
        sanitized["projects"] = [p.strip() for p in projects if p.strip()]

    exp = sanitized.get("experience_years")
    if exp is not None:
        if isinstance(exp, bool) or not isinstance(exp, (int, float)) or float(exp) < 0:
            return None, "Field 'experience_years' must be null or a non-negative number (0 or more)."

    resume_text = sanitized.get("resume_text")
    if resume_text is None:
        sanitized["resume_text"] = ""
    elif not isinstance(resume_text, str):
        return None, "Field 'resume_text' must be a string."

    return sanitized, None


def resolve_display_candidate(
    state: Dict[str, Any],
    active_cand: Dict[str, Any],
    cand_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve sanitized candidate record from workflow state before falling back to map."""
    for item in state.get("retrieved_context") or []:
        if item.get("source") in {"candidates.json", "uploaded_candidate"}:
            return sanitize_candidate_record(item)
    state_cid = str(state.get("candidate_id") or "")
    if state_cid and state_cid == str(active_cand.get("candidate_id") or ""):
        return sanitize_candidate_record(active_cand)
    if state_cid in cand_map:
        return sanitize_candidate_record(cand_map[state_cid])
    return {}


def _render_decision_badge(
    decision: str,
    ffn_predicted_class: str,
    judge_verdict: str,
    needs_review: bool,
) -> None:
    label = decision if decision else "UNAPPROVED / NO OUTPUT"
    color = DECISION_COLORS.get(decision, "#6b7280")
    st.markdown(
        f"""
        <div style="display:inline-block;padding:10px 20px;border-radius:8px;
                    background-color:{color};color:white;font-weight:700;font-size:20px;">
            SYNTHETIC ADVISORY CLASS: {label}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "**Scope & Non-Authorization Boundary:** All outputs are from an educational synthetic "
        "simulation only. **No HireMind output authorizes real-world employment decisions.**"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Synthetic FFN Predicted Class",
        ffn_predicted_class or ("Hold (Missing Info)" if decision == "Hold" else "Skipped / N/A"),
    )
    m2.metric(
        "Workflow Judge Validation",
        str(judge_verdict or "SKIPPED").upper(),
    )
    m3.metric(
        "Workflow Human-Review Flag",
        "REQUIRED (True)" if needs_review else "NOT TRIGGERED (False)",
    )
    if needs_review:
        st.error(
            "**NEEDS HUMAN REVIEW:** Workflow human review is required "
            "(due to Judge retry exhaustion, Decision code-check failure, or Stability Auditor "
            "fragility `stability_score < 0.55`). No hiring action is authorized."
        )


def main() -> None:
    st.title("HireMind – Autonomous Hiring Intelligence System")
    st.caption(
        "Educational Capstone Simulation | Advisory decision support only — "
        "does not authorize real employment decisions. No personal characteristics "
        "(name, gender, age, religion, caste, photo) are used."
    )

    candidates, roles = load_records()
    cand_map = {c["candidate_id"]: c for c in candidates}
    role_map = {r["role_id"]: r for r in roles}

    with st.sidebar:
        st.header("1. Record Selection or Upload")
        mode = st.radio("Input Mode", ["Select Existing Candidate", "Upload Candidate JSON"])
        role_options = [f"{r['role_id']} — {r['title']}" for r in roles]
        selected_role_str = st.selectbox("Target Job Role", role_options)
        selected_job_id = selected_role_str.split(" — ")[0]

        custom_candidate: Optional[Dict[str, Any]] = None
        selected_candidate_id = candidates[0]["candidate_id"]
        upload_error: Optional[str] = None

        if mode == "Select Existing Candidate":
            cand_ids = [c["candidate_id"] for c in candidates]
            selected_candidate_id = st.selectbox(
                "Candidate ID",
                cand_ids,
                index=cand_ids.index("C145") if "C145" in cand_ids else 0,
            )
            active_cand = cand_map[selected_candidate_id]
        else:
            uploaded = st.file_uploader("Upload Candidate JSON", type=["json"])
            if uploaded is not None:
                try:
                    raw_obj = json.loads(uploaded.read().decode("utf-8"))
                    parsed_cand, err_msg = validate_and_normalize_uploaded_candidate(raw_obj)
                    if err_msg or parsed_cand is None:
                        upload_error = err_msg or "Invalid uploaded candidate JSON."
                        active_cand = cand_map[selected_candidate_id]
                    else:
                        custom_candidate = parsed_cand
                        selected_candidate_id = str(custom_candidate["candidate_id"])
                        active_cand = custom_candidate
                except Exception as exc:
                    upload_error = f"Could not parse uploaded JSON safely: {exc}"
                    active_cand = cand_map[selected_candidate_id]
            else:
                active_cand = cand_map[selected_candidate_id]

        if upload_error:
            st.error(upload_error)

        if not get_openrouter_api_key():
            st.caption(
                "OpenRouter key not detected in this process environment; runs will use "
                "deterministic fallback mode (in Colab, export OPENROUTER_API_KEY to os.environ before launching Streamlit)."
            )

        run_btn = st.button(
            "Run HireMind Evaluation",
            type="primary",
            width="stretch",
            disabled=bool(upload_error),
        )

    if run_btn and not upload_error:
        with st.spinner("Running 12-node LangGraph hiring workflow..."):
            try:
                result_state = run_hiremind_case(
                    candidate_id=selected_candidate_id,
                    job_id=selected_job_id,
                    custom_candidate=custom_candidate,
                )
                st.session_state["last_state"] = result_state
            except Exception as exc:
                st.error(f"Workflow execution encountered a recoverable error: {exc}")

    state: Dict[str, Any] = st.session_state.get("last_state", {})
    tab_eval, tab_history, tab_logs = st.tabs(
        ["Current Evaluation", "SQLite History", "Execution Log (hiremind.log)"]
    )

    with tab_eval:
        if not state:
            st.info("Select a candidate and job role in the sidebar, then click **Run HireMind Evaluation**.")
        else:
            errors = state.get("errors") or []
            if errors:
                for err in errors:
                    st.warning(f"System Notice / Error: {err}")

            report = state.get("final_report") or {}
            flags = state.get("routing_flags") or {}
            sf = state.get("skill_features") or {}
            iv = state.get("interview_eval") or {}
            probs = state.get("decision_probs") or {}
            audit = state.get("stability_audit") or {}
            ffn_pred_cls = str(
                report.get("synthetic_ffn_predicted_class")
                or (max(probs, key=probs.get) if probs else "")
            )

            # 11 & 12: Separated Synthetic Class, Judge Validation, and Human Review Status
            _render_decision_badge(
                decision=str(state.get("decision") or ""),
                ffn_predicted_class=ffn_pred_cls,
                judge_verdict=str(state.get("judge_verdict") or ""),
                needs_review=bool(state.get("needs_human_review")),
            )
            st.write(f"**Route Taken:** `{flags.get('route_taken', 'unknown')}` | **Status:** {report.get('status_banner', '')}")
            llm_exec = report.get("llm_execution") or {}
            if llm_exec:
                st.caption(
                    f"**LLM Mode:** `{llm_exec.get('status')}` | Model: `{llm_exec.get('model_id')}` "
                    f"(live calls: `{llm_exec.get('live_calls', 0)}`, fallback calls: `{llm_exec.get('fallback_calls', 0)}`)"
                )

            # 2: Sanitized Resume Summary & Role Context
            col_cand, col_role = st.columns(2)
            with col_cand:
                st.subheader("2. Sanitized Candidate Resume Summary")
                display_cand = resolve_display_candidate(state, active_cand, cand_map)
                if display_cand:
                    exp_val = display_cand.get("experience_years")
                    exp_str = "MISSING (null)" if exp_val is None else f"{exp_val} years"
                    st.write(f"**Candidate ID:** `{display_cand.get('candidate_id')}` | **Experience:** `{exp_str}`")
                    st.info(display_cand.get("resume_text") or "(Empty resume_text)")
                    st.write(f"**Projects:** {', '.join(display_cand.get('projects') or []) or '(none)'}")
                else:
                    st.warning("Candidate record not found.")

            with col_role:
                st.subheader("Target Role Requirements")
                role_obj = role_map.get(state.get("job_id", ""), {})
                if role_obj:
                    st.write(f"**Role:** {role_obj.get('title')} (`{role_obj.get('role_id')}`)")
                    st.write(f"**Minimum Experience:** `{role_obj.get('min_experience')}` years")
                    st.write(f"**Required Skills:** {', '.join(role_obj.get('required_skills') or [])}")
                    st.write(f"**Preferred Projects:** {', '.join(role_obj.get('preferred_projects') or [])}")
                else:
                    st.warning("Job role not found.")

            # 3, 4, 5: Skill-Match Bar, Matched/Missing Skills, Gaps
            st.divider()
            st.subheader("3–5. Skill-Match Analysis & Gaps")
            if sf:
                ratio = float(sf.get("skill_match_ratio", 0.0))
                st.progress(
                    min(1.0, max(0.0, ratio)),
                    text=f"Skill-Match Ratio: {ratio:.0%} ({len(sf.get('matched_skills', []))}/{sf.get('required_skills_count', 0)} required skills)",
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.write("**Matched Skills:**")
                    st.success(", ".join(sf.get("matched_skills") or []) or "None")
                with c2:
                    st.write("**Missing Skills:**")
                    st.warning(", ".join(sf.get("missing_skills") or []) or "None")
                with c3:
                    st.write("**Experience & Project Gaps:**")
                    st.write(f"• Experience Gap: `{sf.get('experience_gap', 0):+.1f}` yrs")
                    st.write(f"• Project Depth: `{sf.get('project_depth', 'n/a')}` (Sim: `{sf.get('project_similarity', 0.0):.4f}`)")
                    for g in sf.get("gaps") or []:
                        st.write(f"• {g}")
            else:
                st.info("Skill scoring skipped (missing information or unknown ID).")

            # 7: Separate Logistic Regression & PyTorch FFN Panels
            st.divider()
            st.subheader("7. Trained Model Predictions (Separated from LLM Text)")
            ml_col, dl_col = st.columns(2)
            with ml_col:
                st.markdown("#### Logistic Regression (Fit Level Model)")
                if state.get("fit_level"):
                    st.metric(
                        "Predicted Fit Level",
                        state.get("fit_level"),
                        f"Fit Prob (Strong+Moderate): {state.get('fit_probability', 0.0):.4f}",
                    )
                    cp = state.get("class_probabilities") or {}
                    fig_lr = go.Figure(
                        go.Bar(
                            x=list(cp.keys()),
                            y=list(cp.values()),
                            marker_color="#2563eb",
                        )
                    )
                    fig_lr.update_layout(height=240, margin=dict(l=10, r=10, t=20, b=20), yaxis_range=[0, 1])
                    st.plotly_chart(fig_lr, width="stretch")
                else:
                    st.info("fit_level left empty (model skipped).")

            with dl_col:
                st.markdown("#### PyTorch FFN (Synthetic Decision Model)")
                if probs:
                    top_ffn = max(probs, key=probs.get)
                    st.metric("FFN Top Class", top_ffn, f"P({top_ffn}) = {probs[top_ffn]:.4f}")
                    fig_ffn = go.Figure(
                        go.Bar(
                            x=list(probs.keys()),
                            y=list(probs.values()),
                            marker_color=[DECISION_COLORS.get(k, "#6b7280") for k in probs.keys()],
                        )
                    )
                    fig_ffn.update_layout(height=240, margin=dict(l=10, r=10, t=20, b=20), yaxis_range=[0, 1])
                    st.plotly_chart(fig_ffn, width="stretch")
                else:
                    st.info("FFN decision scoring skipped.")

            # 6: Prominent SIMULATED INTERVIEW Section
            st.divider()
            st.subheader("6. Simulated Interview Assessment")
            st.warning(
                "**SIMULATED INTERVIEW — NOT REAL EVIDENCE:** All interview questions, notes, "
                "and 1–5 scores below are AI/profile-simulated and are NOT real evidence of a candidate's ability."
            )
            if iv:
                s_c1, s_c2, s_c3, s_c4 = st.columns(4)
                s_c1.metric("Simulated Flag", "TRUE (Simulated)")
                s_c2.metric("Problem Solving (Sim.)", f"{iv.get('problem_solving')}/5")
                s_c3.metric("Communication (Sim.)", f"{iv.get('communication')}/5")
                s_c4.metric("Technical Depth (Sim.)", f"{iv.get('technical_depth')}/5")
                st.write(
                    f"**Extra Borderline Questions Asked:** `{iv.get('extra_questions_asked')}` "
                    f"({len(iv.get('questions') or [])} total questions)"
                )
                for idx_q, q_text in enumerate(iv.get("questions") or [], start=1):
                    st.write(f"{idx_q}. {q_text}")
                st.caption(f"**Simulated Assessment Notes:** {iv.get('notes', '')}")
            else:
                st.info("Simulated interview skipped (missing information or unknown ID).")

            # 10: Stability Auditor (Part G)
            st.divider()
            st.subheader("10. Stability Auditor (Part G Own Contribution)")
            if audit:
                a1, a2, a3 = st.columns(3)
                a1.metric("Perturbation Stability Score", f"{audit.get('stability_score', 0.0):.4f}")
                a2.metric("Fragility Classification", str(audit.get("fragility_level", "N/A")))
                a3.metric("Fragile Human-Review Flag (<0.55)", str(audit.get("fragile_human_review", False)))
                hyp_block = audit.get("hypothetical_sensitivity_experiments") or {}
                with st.expander("Hypothetical Model-Sensitivity Experiments (NOT Candidate Evidence)"):
                    st.warning(hyp_block.get("disclaimer", "Hypothetical model-sensitivity analysis only."))
                    for exp in hyp_block.get("experiments") or []:
                        st.write(
                            f"• {exp['hypothetical_change']} → Hypothetical Hire Prob: "
                            f"`{exp['hypothetical_hire_probability']:.4f}` (`{exp['hire_prob_delta']:+.4f}`), "
                            f"Hypothetical Class: `{exp['hypothetical_top_class']}`"
                        )
            else:
                st.info("Stability Auditor skipped.")

            # 8 & 9: Agent Trace, Reasoning, Judge & Replanner Retries
            st.divider()
            st.subheader("8–9. Reasoning, Judge & Replanner Trace")
            st.write("**Evidence-Linked Reasoning:**")
            st.write(state.get("reasoning") or "(No reasoning generated)")

            j1, j2, j3 = st.columns(3)
            j1.metric("Judge Verdict", str(state.get("judge_verdict") or "N/A").upper())
            j2.metric("Replanner Retries Used", f"{state.get('retry_count', 0)} / 2")
            j3.metric("Decision Check Attempts", str(state.get("decision_check_attempts", 0)))
            if state.get("judge_feedback"):
                st.write(f"**Judge Feedback:** {state.get('judge_feedback')}")
            struct_checks = flags.get("judge_structured_checks") or report.get("judge_structured_checks")
            if struct_checks:
                with st.expander("Structured Judge Evidence Checks"):
                    st.json(struct_checks)
            if state.get("replan_guidance"):
                st.write("**Replanner Guidance Applied:**")
                st.json(state.get("replan_guidance"))

            st.write("**Ordered Agent Workflow Execution Trace:**")
            for idx_s, step_line in enumerate(state.get("step_outputs") or [], start=1):
                st.text(f"{idx_s:02d}. {step_line}")

    with tab_history:
        st.subheader("Persisted SQLite Records (hiremind.db)")
        results_rows = fetch_hiring_results()
        st.write("**`hiring_results` Table (append-only):**")
        st.dataframe(results_rows, width="stretch")
        logs_rows = fetch_reasoning_logs()
        st.write(f"**`reasoning_logs` Table (latest 50 of {len(logs_rows)} rows):**")
        st.dataframe(logs_rows[-50:], width="stretch")

    with tab_logs:
        st.subheader("Execution Log (outputs/hiremind.log)")
        if LOG_FILE.exists():
            lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
            st.text("\n".join(lines[-100:]))
        else:
            st.info("hiremind.log has not been written yet.")


if __name__ == "__main__":
    main()
