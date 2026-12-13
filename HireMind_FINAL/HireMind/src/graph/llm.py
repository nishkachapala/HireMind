"""OpenRouter LLM client with Colab Secret support, error classification, and fallback."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from src.storage.logger import log_step_event

DEFAULT_OPENROUTER_MODEL = os.environ.get("HIREMIND_LLM_MODEL", "openai/gpt-4o-mini")

_TRACKER_LOCK = threading.Lock()
_USAGE_TRACKER: Dict[str, Any] = {
    "live_calls": 0,
    "fallback_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "per_node": {},
}


def reset_llm_usage_tracker() -> None:
    """Reset cumulative OpenRouter usage counters for a clean run or suite."""
    with _TRACKER_LOCK:
        _USAGE_TRACKER["live_calls"] = 0
        _USAGE_TRACKER["fallback_calls"] = 0
        _USAGE_TRACKER["prompt_tokens"] = 0
        _USAGE_TRACKER["completion_tokens"] = 0
        _USAGE_TRACKER["total_tokens"] = 0
        _USAGE_TRACKER["per_node"] = {}


def get_llm_usage_snapshot() -> Dict[str, Any]:
    """Return a deep-copied snapshot of OpenRouter call and token counters."""
    with _TRACKER_LOCK:
        return {
            "live_calls": int(_USAGE_TRACKER["live_calls"]),
            "fallback_calls": int(_USAGE_TRACKER["fallback_calls"]),
            "prompt_tokens": int(_USAGE_TRACKER["prompt_tokens"]),
            "completion_tokens": int(_USAGE_TRACKER["completion_tokens"]),
            "total_tokens": int(_USAGE_TRACKER["total_tokens"]),
            "per_node": {k: dict(v) for k, v in _USAGE_TRACKER["per_node"].items()},
        }


def record_llm_response_usage(node_name: str, resp: Any = None, used_fallback: bool = False) -> None:
    """Safely record non-sensitive call count and token usage from an LLM response."""
    prompt_t = 0
    comp_t = 0
    total_t = 0
    if resp is not None:
        usage = getattr(resp, "usage_metadata", None)
        if isinstance(usage, dict):
            prompt_t = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            comp_t = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            total_t = int(usage.get("total_tokens") or (prompt_t + comp_t))
        else:
            meta = getattr(resp, "response_metadata", None) or {}
            tok = meta.get("token_usage") if isinstance(meta, dict) else {}
            if isinstance(tok, dict):
                prompt_t = int(tok.get("prompt_tokens") or 0)
                comp_t = int(tok.get("completion_tokens") or 0)
                total_t = int(tok.get("total_tokens") or (prompt_t + comp_t))

    with _TRACKER_LOCK:
        if used_fallback:
            _USAGE_TRACKER["fallback_calls"] += 1
        else:
            _USAGE_TRACKER["live_calls"] += 1
        _USAGE_TRACKER["prompt_tokens"] += prompt_t
        _USAGE_TRACKER["completion_tokens"] += comp_t
        _USAGE_TRACKER["total_tokens"] += total_t
        node_entry = _USAGE_TRACKER["per_node"].setdefault(
            node_name, {"live_calls": 0, "fallback_calls": 0, "total_tokens": 0}
        )
        if used_fallback:
            node_entry["fallback_calls"] += 1
        else:
            node_entry["live_calls"] += 1
        node_entry["total_tokens"] += total_t


def get_openrouter_api_key() -> Optional[str]:
    """Fetch OPENROUTER_API_KEY from env or Colab Secrets without logging or persisting it."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata  # type: ignore

        colab_key = (userdata.get("OPENROUTER_API_KEY") or "").strip()
        if colab_key:
            os.environ["OPENROUTER_API_KEY"] = colab_key
            return colab_key
    except Exception:
        pass
    return None


def _classify_api_error(exc: Exception) -> str:
    """Classify OpenRouter exceptions into auth, rate_limit, timeout, or api_error."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "401" in msg or "403" in msg or "authentication" in msg or "unauthorized" in msg:
        return "authentication_error"
    if "429" in msg or "rate" in msg or "quota" in msg:
        return "rate_limit_error"
    if "timeout" in msg or "timed out" in msg:
        return "timeout_error"
    return f"api_error ({type(exc).__name__})"


def verify_openrouter_connection() -> Dict[str, Any]:
    """Verify whether a live OpenRouter connection works using the configured model ID."""
    api_key = get_openrouter_api_key()
    if not api_key:
        return {
            "connected": False,
            "status": "BLOCKED",
            "model_id": DEFAULT_OPENROUTER_MODEL,
            "reason": "OPENROUTER_API_KEY not found in environment or Google Colab Secrets.",
        }
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=DEFAULT_OPENROUTER_MODEL,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.0,
            max_tokens=8,
            timeout=20,
            max_retries=0,
        )
        resp = llm.invoke([HumanMessage(content='Reply strictly with {"ok": true}')])
        return {
            "connected": True,
            "status": "CONNECTED",
            "model_id": DEFAULT_OPENROUTER_MODEL,
            "sample_response_len": len(str(resp.content or "")),
        }
    except Exception as exc:
        return {
            "connected": False,
            "status": "BLOCKED",
            "model_id": DEFAULT_OPENROUTER_MODEL,
            "reason": f"OpenRouter connection failed: {_classify_api_error(exc)}",
        }


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM output, stripping optional markdown fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start == -1:
            raise
        parsed, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from LLM")
    return parsed


def invoke_openrouter_json(
    record_id: str,
    node_name: str,
    system_prompt: str,
    user_prompt: str,
    fallback_fn: Callable[[], Dict[str, Any]],
    errors_list: Optional[List[str]] = None,
    max_attempts: int = 2,
) -> Tuple[Dict[str, Any], bool]:
    """Call OpenRouter LLM with bounded retries; falls back deterministically on absence/error.

    Returns (result_dict, used_fallback_bool). Never increments LangGraph retry_count.
    """
    api_key = get_openrouter_api_key()
    if not api_key:
        msg = "OPENROUTER_API_KEY not configured; using deterministic fallback (NOT live LLM)."
        log_step_event(record_id, node_name, msg, level="INFO")
        record_llm_response_usage(node_name, used_fallback=True)
        return fallback_fn(), True

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=DEFAULT_OPENROUTER_MODEL,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.0,
            timeout=25,
            max_retries=0,
        )
    except Exception as exc:
        err_msg = f"OpenRouter client init error ({_classify_api_error(exc)})"
        log_step_event(record_id, node_name, err_msg, level="WARN")
        if errors_list is not None:
            errors_list.append(err_msg)
        record_llm_response_usage(node_name, used_fallback=True)
        return fallback_fn(), True

    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            parsed = _extract_json_object(str(resp.content))
            record_llm_response_usage(node_name, resp=resp, used_fallback=False)
            return parsed, False
        except Exception as exc:
            kind = _classify_api_error(exc)
            last_err = f"OpenRouter attempt {attempt}/{max_attempts} failed ({kind})"
            log_step_event(record_id, node_name, last_err, level="WARN")
            if kind == "authentication_error":
                break
            if attempt < max_attempts and kind in {"rate_limit_error", "timeout_error"}:
                time.sleep(1.5)

    fallback_msg = f"{last_err}; switched to deterministic fallback (NOT live LLM)."
    if errors_list is not None:
        errors_list.append(fallback_msg)
    log_step_event(record_id, node_name, fallback_msg, level="WARN")
    record_llm_response_usage(node_name, used_fallback=True)
    return fallback_fn(), True
