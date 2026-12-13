"""Day 3 - Phase 1: Structured hiremind.log writer with secret & PII redaction."""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import OUTPUTS_DIR, ensure_directories

LOG_FILE = OUTPUTS_DIR / "hiremind.log"

_SECRET_PATTERNS = [
    re.compile(r"sk-or-[A-Za-z0-9\-_]{8,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-_.]{10,}", re.IGNORECASE),
    re.compile(r"(OPENROUTER_API_KEY\s*[:=]\s*)([^\s,;]+)", re.IGNORECASE),
]

_PII_LOG_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{4}\b"),
    re.compile(r"\b(?:age|aged)\s*[:=]?\s*\d{2}\b", re.IGNORECASE),
    re.compile(r"\b(?:gender|sex|religion|caste)\s*[:=]\s*[A-Za-z]+\b", re.IGNORECASE),
]


def redact_sensitive_text(text: str) -> str:
    """Strip any API keys or PII patterns before writing logs or DB entries."""
    cleaned = str(text or "")
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        cleaned = cleaned.replace(env_key, "[REDACTED_API_KEY]")
    for pat in _SECRET_PATTERNS:
        if pat.groups == 2:
            cleaned = pat.sub(r"\1[REDACTED_API_KEY]", cleaned)
        else:
            cleaned = pat.sub("[REDACTED_API_KEY]", cleaned)
    for pat in _PII_LOG_PATTERNS:
        cleaned = pat.sub("[REDACTED_PII]", cleaned)
    return cleaned.replace("\n", " ").strip()


def log_step_event(
    record_id: str,
    node: str,
    message: str,
    level: str = "INFO",
    log_path: Optional[Path] = None,
) -> str:
    """Append a formatted line to hiremind.log: YYYY-MM-DD HH:MM:SS LEVEL record_id node message."""
    ensure_directories()
    target = log_path or LOG_FILE
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_record = redact_sensitive_text(record_id or "UNKNOWN")
    safe_node = redact_sensitive_text(node or "system")
    safe_msg = redact_sensitive_text(message)
    line = f"{timestamp} {level.upper()} {safe_record} {safe_node} {safe_msg}"
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return line
