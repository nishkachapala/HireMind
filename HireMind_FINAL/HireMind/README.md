# HireMind – Autonomous Hiring Intelligence System

**HireMind** is an agentic decision-support capstone project built with **LangGraph**, **LangChain**, **Scikit-learn (Logistic Regression)**, **PyTorch (Feed Forward Neural Network)**, **local Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2`)**, **FAISS**, **SQLite**, and **Streamlit**, designed for top-to-bottom execution in **Google Colab**.

> **Important Scope & Fairness Notice:**
> - **Synthetic Simulation Only:** All candidates, roles, scores, and interview evaluations are 100% synthetic.
> - **Simulated Interviews:** Every interview assessment is explicitly labelled `SIMULATED INTERVIEW` (`"simulated": true`) and is **not** real evidence of a candidate's ability.
> - **No Protected Attributes:** `name`, `gender`, `age`, `religion`, `caste`, `photo`, emails, and phone numbers are strictly excluded from datasets, embeddings, prompts, and models.
> - **Not for Real Hiring:** Outputs (`Hire`, `Hold`, `Reject`) are advisory recommendations for human review only and must never be used to make real employment decisions.

---

## 1. System Architecture & LangGraph Workflow

```mermaid
flowchart TB
    subgraph UI["Streamlit Presentation Layer (app/streamlit_app.py)"]
        ST["Record Select / Safe Upload • Sanitized Summary • Skill Bar & Gaps<br/>Separate LR & FFN Panels • SIMULATED INTERVIEW Label<br/>Stability Auditor • Trace & Retries • Decision Badge • NEEDS HUMAN REVIEW"]
    end

    subgraph LG["12-Node LangGraph Orchestrator (src/graph/workflow.py)"]
        START([START]) --> P["1. Planner"]
        P --> R["2. Retrieval"]
        R -->|"Unknown ID"| FS["12. Final Synthesizer"]
        R -->|"Missing resume/skills or null exp"| RE["8. Reasoning"]
        R -->|"Complete record (incl. 0 yrs)"| SA["3. Skill Analysis"]
        SA --> FP["4. Fit Prediction (LR Tool)"]
        FP -->|"Borderline OR max(prob) < 0.5"| IVE["5. Interview Sim (Extended >=5 Qs)"]
        FP -->|"Clear fit"| IVS["5. Interview Sim (Standard 3 Qs)"]
        IVE --> DM["6. Decision Model (FFN Tool)"]
        IVS --> DM
        DM --> STAB["7. Stability Auditor (Part G)"]
        STAB --> RE
        RE --> J["9. Judge (7 Rules)"]
        J -->|"Fail & retry_count < 2"| RP["10. Replanner (retry_count += 1)"]
        RP -->|"failed_step (+ downstream cascade)"| SA
        RP -->|"failed_step = reasoning"| RE
        J -->|"Fail & retry_count == 2 (needs_human_review=True)"| FS
        J -->|"Pass"| DEC["11. Decision (Code-Checked Rule)"]
        DEC -->|"Code check fails 1st time"| DEC
        DEC -->|"Pass OR 2nd check fail (needs_human_review=True)"| FS
        FS --> SAVE["Append SQLite & hiremind.log"]
        SAVE --> END([END])
    end

    subgraph Persistence["Google Drive / Local Persistence"]
        DATA["data/: 5 synthetic datasets + test_split_ids.json + manifest"]
        ART["artifacts/: logreg_fit.joblib, ffn_decision.pt, all-MiniLM-L6-v2, faiss_candidates/"]
        DB["outputs/hiremind.db (hiring_results, reasoning_logs)"]
        LOG["outputs/hiremind.log"]
    end

    UI <--> LG
    R <--> DATA
    R <--> ART
    SA <--> ART
    FP <--> ART
    DM <--> ART
    STAB <--> ART
    SAVE --> DB
    SAVE --> LOG
```

---

## 2. All 12 LangGraph Agents (Roles, Inputs & Outputs)

| # | Agent Node | Role / Responsibility | Inputs | Outputs |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `planner` | Generates ordered list of valid graph steps (`plan`) and initializes counters. | `candidate_id`, `job_id` | `plan`, `retry_count=0`, `needs_human_review=False` |
| **2** | `retrieval` | Fetches candidate & role, strips PII, queries train-only FAISS index, checks unknown IDs / missing fields (`0` yrs valid). | `candidate_id`, `job_id` | `retrieved_context`, `routing_flags` |
| **3** | `skill_analysis` | Matches canonical skills grounded in candidate record, computes `experience_gap`, calls `all-MiniLM-L6-v2` `project_similarity`, identifies gaps. | Sanitized candidate & role | `skill_features` |
| **4** | `fit_prediction` | Calls saved Logistic Regression tool (`predict_fit_lr_tool`) to predict 5-class fit & `fit_probability`. | `skill_features` | `fit_level`, `class_probabilities`, `fit_probability`, `is_borderline` |
| **5** | `interview_simulation` | Generates skill/gap questions (≥5 on borderline route, 3 standard) and profile-grounded 1–5 scores (`simulated=True`). | `skill_features`, `fit_level`, `routing_flags` | `interview_eval` |
| **6** | `decision_model` | Calls saved PyTorch FFN tool (`predict_decision_ffn_tool`) for `Hire/Hold/Reject` probabilities. | `interview_eval`, `fit_probability` | `decision_probs` |
| **7** | `stability_auditor` | *(Part G)* Runs 81-point perturbation test & hypothetical sensitivity experiments via saved LR+FFN; flags `< 0.55` without altering FFN class. | `skill_features`, `interview_eval`, `decision_probs` | `stability_audit` |
| **8** | `reasoning` | Writes requirement-by-requirement comparison, uncertainty, and proposed decision (or explains missing fields on Hold route). | All prior state fields | `reasoning` |
| **9** | `judge` | Audits `reasoning` & outputs against raw evidence across 7 rules (skills, zero hallucinations, scores, decision alignment, zero PII, simulated tag, hypothetical guard). | Raw evidence + `reasoning` | `judge_verdict`, `failed_step`, `judge_feedback` |
| **10** | `replanner` | Increments `retry_count` (max 2) and writes targeted corrective guidance for `failed_step`. | `judge_feedback`, `failed_step`, `retry_count` | `retry_count`, `replan_guidance` |
| **11** | `decision` | Runs post-Judge deterministic rule (`missing_info -> Hold`, else `argmax(decision_probs)`) with code self-check (1 retry max). | `decision_probs`, `routing_flags`, `stability_audit` | `decision`, `decision_reason`, `needs_human_review` |
| **12** | `final_synthesizer` | Builds final report with `SIMULATED INTERVIEW` & `NEEDS HUMAN REVIEW` banners and appends to `hiremind.db` + `hiremind.log`. | Full terminal state | `final_report` |

---

## 3. Model, Embedding & LLM Choices

- **LLM (`openai/gpt-4o-mini` via OpenRouter):** Used strictly as-is (no fine-tuning/quantization) via `OPENROUTER_API_KEY` from Colab Secrets. Bounded 2-attempt retry with deterministic evidence-grounded fallback if API key is absent or network fails.
- **Embeddings (`sentence-transformers/all-MiniLM-L6-v2`):** Lightweight 384-dim open-source Hugging Face encoder run locally inside Colab/workspace for `project_similarity` and train-only FAISS indexing (`artifacts/faiss_candidates/`).
- **ML Model (Multinomial Logistic Regression):** Trained on `[skill_match_ratio, experience_gap, project_similarity]` with `StandardScaler` fitted strictly on training candidates (`class_weight="balanced"`, `max_iter=1000`). Chosen for interpretable calibrated probabilities across all 5 fit classes and 5-fold `StratifiedGroupKFold(groups=candidate_id)` out-of-fold probability generation.
- **DL Model (PyTorch FFN):** `Linear(4,32) → ReLU → Dropout(0.15) → Linear(32,16) → ReLU → Linear(16,3)` with `CrossEntropyLoss`, `Adam(lr=1e-3, weight_decay=1e-4)`, and early stopping (`patience=30`) on a candidate-grouped internal validation split. Chosen to learn non-linear interactions between `[problem_solving, communication, technical_depth, fit_probability]`.

---

## 4. Synthetic Dataset Design & Leakage Safeguards

All datasets were generated deterministically via [src/data_gen.py](src/data_gen.py) (`seed=42`) using domain-authored role templates and local `all-MiniLM-L6-v2` embeddings, then audited by [src/data_validate.py](src/data_validate.py) into [data/synthetic_data_manifest.json](data/synthetic_data_manifest.json) and [data/test_split_ids.json](data/test_split_ids.json):

| File | Records | Purpose & Design |
| :--- | :---: | :--- |
| [data/candidates.json](data/candidates.json) | `160` | Strictly PII-free profiles (`C001`–`C116` train, `C117`–`C144` test, `C145`–`C160` eval). Includes `21` valid `0`-year profiles, `11` tagged noisy profiles, and `3` missing-info edge profiles (`C158` null exp, `C159` empty skills, `C160` empty resume). |
| [data/job_roles.json](data/job_roles.json) | `10` | `J001`–`J010` spanning Data Science, Backend, ML, Junior Data Analyst (`min_experience=0`), DevOps, Full Stack, Security, Data Eng, NLP/GenAI, Product Analytics. |
| [data/fit_train.csv](data/fit_train.csv) | `350` | Exact `70` rows per fit class (`56` train / `14` test per class) labelled via multi-factor weighted composite + boundary noise. |
| [data/interview_feedback.csv](data/interview_feedback.csv) | `350` | Balanced decisions (`117 Hire`, `117 Hold`, `116 Reject`; train `94/93/93`, test `23/24/23`). Day 2 writes genuine 5-fold candidate-grouped OOF LR `fit_probability` values to [artifacts/interview_feedback_oof.csv](artifacts/interview_feedback_oof.csv) while keeping original Day 1 CSV untouched. |
| [data/eval_cases.json](data/eval_cases.json) | `16` | Manually authored `E01`–`E16` (`easy`, `borderline`, `difficult`) including **5 similar-candidate pairs (`G1`–`G5`)** and valid `0`-yr / missing-info cases. Completely isolated from training and FAISS. |

---

## 5. Setup & Execution (Google Colab & Local)

### Google Colab (Recommended Top-to-Bottom Workflow)
1. Upload the `HireMind` folder to `/content/drive/MyDrive/HireMind` (or mount Drive in Cell 1 of [notebooks/HireMind.ipynb](notebooks/HireMind.ipynb)).
2. Add `OPENROUTER_API_KEY` in **Colab Secrets** (left sidebar key icon).
3. Open [notebooks/HireMind.ipynb](notebooks/HireMind.ipynb) and click **Runtime → Run all** (Steps `1`–`12`): mounts Drive, configures `/content/drive/MyDrive/HireMind`, installs `requirements.txt` + `cloudflared`, retrieves `OPENROUTER_API_KEY` from Colab Secrets and verifies OpenRouter connectivity, validates datasets, loads existing LR/FFN/FAISS artifacts without retraining, initializes LangGraph, runs the 12-scenario suite + 16-case evaluation + Single-LLM baseline, and prints the public `trycloudflare.com` Streamlit URL.

### Local Installation & Commands
```bash
python -m venv .venv
.\.venv\Scripts\activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.run_day1          # Phase 1-3: data generation, validation, FAISS
python -m src.run_day2          # Train LR (5-fold OOF) + PyTorch FFN + tool smoke tests
python -m src.run_day3_tests    # Run 12 end-to-end LangGraph scenarios -> hiremind.db & hiremind.log
python -m src.evaluation.run_eval
streamlit run app/streamlit_app.py
```

---

## 6. Evaluation Results

### A. Trained Models vs. Baselines (70 Held-Out Test Rows)
| Model / Baseline | Accuracy | Macro F1 | Avg Latency (ms/sample) | Memory / Artifact Footprint |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression (5-Class Fit)** | **0.9000** | **0.8994** | `0.009117` | `12.057 KB` peak RAM + `1,886 B` artifacts |
| Skill-Ratio Threshold Baseline | `0.7000` | `0.6955` | **0.000443** | `0.979 KB` peak RAM + `0 B` artifacts |
| **PyTorch FFN (3-Class Decision)** | **0.9714** | **0.9716** | **0.028152** | `9.308 KB` peak RAM + `7,032 B` artifacts |
| Interview-Score Threshold Baseline | `0.8143` | `0.8121` | `0.059236` | `1.211 KB` peak RAM + `0 B` artifacts |

*Honest Trade-Off Note:* Both trained models beat their baselines by `+20.0%` and `+15.7%` accuracy respectively, at the cost of higher memory footprint than pure-Python threshold rules (and higher per-sample latency for Logistic Regression).

### B. Whole-System & Part G Ablation (`16` `eval_cases.json` Cases, `5` Similar Pairs)
| System Mode | Accuracy | Macro F1 | Pair Consistency (`G1`–`G5`) | Mean / Min Stability | Human-Review Flags | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HireMind (With Part G)** | `1.0000` (`16/16`) | `1.0000` | `1.0000` (`5/5`) | `0.9069` / `0.5185` | `2` (`E11`, `E13`) | `601.61 ms` |
| **HireMind (Without Part G)** | `1.0000` (`16/16`) | `1.0000` | `1.0000` (`5/5`) | `N/A` | `0` | `439.37 ms` |
| **Single-LLM Baseline (`openai/gpt-4o-mini`)** | **`BLOCKED`** | **`BLOCKED`** | **`BLOCKED`** | `N/A` | `N/A` | `N/A` |

> **Single-LLM Evaluation Status (`BLOCKED` in Local Environment):** `OPENROUTER_API_KEY` was not configured locally during Day 3–4, so [src/evaluation/run_eval.py](src/evaluation/run_eval.py) honestly marked `single_llm_baseline.status = "BLOCKED"` instead of substituting deterministic fallback outputs. Running Step 11 of [notebooks/HireMind.ipynb](notebooks/HireMind.ipynb) in Google Colab with `OPENROUTER_API_KEY` in Colab Secrets executes the live OpenRouter Single-LLM comparison automatically.

### C. Defaults Used
All project brief defaults were retained with evidence:
- `fit_probability = P(Strong Fit) + P(Moderate Fit)`
- Borderline route threshold: `fit_level == "Borderline"` or `max(class_probabilities) < 0.50`
- Max Judge retries: `2` (`retry_count` ∈ `{0, 1, 2}`)
- Stability Auditor fragility threshold: `stability_score < 0.55`

---

## 7. Documented Edge & Failure Cases (Observed from Day 3 Runs)

| # | Case & Input | Expected | Actual Output / Observed Log | Root Cause | System Response |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Missing `experience_years = null`** (`C158`, `J001`) | Skip scoring & interview, `fit_level=""`, Judge pass → `Hold` | `retrieval: missing mandatory fields ['experience_years']; skipping scoring and interview, fit_level left empty` → `judge: pass` → `decision=Hold` | Incomplete candidate record cannot compute `experience_gap` for LR. | Conditional edge bypassed scoring/FFN, `hiring_results` saved `fit_level=""`, `decision="Hold"`. |
| **2** | **Valid `experience_years = 0`** (`C157`, `J004` `min_exp=0`) | Treated as valid entry-level (NOT missing) | Ran full pipeline: `fit_level="Strong Fit"`, `simulated=True`, `FFN Hire=0.7203`, `stability_score=0.5185` → `decision="Hire"`, `needs_human_review=1` | Naive `if not exp:` checks treat `0` as falsy/missing. | Explicit `experience_years is None` check kept `0` valid; Stability Auditor flagged `<0.55` fragility. |
| **3** | **Unknown `candidate_id` (`C999`) / `job_id` (`J999`)** | Report error cleanly, produce no decision | `retrieval: unknown ID error: Unknown candidate_id 'C999'` → `final_synthesizer: ERROR: UNKNOWN IDENTIFIER — NO DECISION PRODUCED`, `decision=""` | Requested ID absent from `candidates.json` or `job_roles.json`. | Routed directly to `final_synthesizer`; wrote `errors` without crashing or fabricating data. |
| **4** | **Judge Failure → Replanner Recovery** (`C145`, `J001`, `judge_fail_once`) | Judge catches hallucination, Replanner retries (`1/2`), passes | `judge: fail (retry_count=0/2): Hallucinated unrecorded skill 'rust'...` → `replanner: retry 1 of 2, failed_step=reasoning` → `judge: pass (retry_count=1)` → `decision=Hire` | Reasoning cited unrecorded skills and omitted simulated tag on first pass. | Judge enforced Rules 2 & 6; Replanner updated `replan_guidance` and fixed rerun. |
| **5** | **Judge Exhaustion (`retry_count == 2`)** (`C145`, `J001`, `judge_fail_always`) | Stop at 2 retries, skip `decision`, set `needs_human_review=1` | `judge: fail (retry_count=2/2)` → bypassed `decision` → `final_synthesizer: NEEDS HUMAN REVIEW (Judge retries exhausted; Decision step skipped/unapproved)`, `decision=""` | Persistent ungrounded claim (`quantumassembly`) and mismatched decision across 2 replans. | Conditional edge exited loop at `retry_count == 2`, left `decision=""`, persisted `needs_human_review=1`. |
| **6** | **Decision Code-Check Failure (2×)** (`C145`, `J001`, `decision_code_fail_twice`) | Post-Judge code check catches wrong class, retries once, escalates | `decision: Decision code check failed (attempt 1/2): got 'Reject', expected 'Hire'` → `(attempt 2/2)` → `NEEDS HUMAN REVIEW`, `decision=""`, `needs_human_review=1` | Post-Judge rule mismatch (`proposed != argmax(decision_probs)`). | Self-retry loop ran `decision` twice, then escalated cleanly to human review. |

---

## 8. Limitations & Synthetic-Data Restrictions
- **Synthetic Data Scope:** All 160 candidates and 350-row training tables are synthetic; real-world resumes contain messy formatting, multi-year overlapping roles, and domain jargon outside the 31 canonical skills.
- **Simulated Interview Boundary:** Simulated 1–5 scores reflect only static resume/project signals, not live candidate problem-solving or communication ability.
- **Local OpenRouter Key Dependency:** Without `OPENROUTER_API_KEY`, LLM nodes operate in deterministic fallback mode and the Single-LLM baseline evaluation stays `BLOCKED` until executed in Colab with a valid secret.
- **No Colab Execution Yet:** [notebooks/HireMind.ipynb](notebooks/HireMind.ipynb) has been authored and JSON-validated locally, and awaits end-to-end execution inside Google Colab.
