"""Zero-dependency Prompt Injection, Secret Redaction & Tool-Call Policy Guard.

Detects OWASP LLM01 / ASI01 prompt-injection markers, redacts common secret/PII
patterns before logging or forwarding, validates tool calls against allowlists,
and emits canonical SHA-256 policy decision digests.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Sequence

INJECTION_PATTERNS = [
    ("IGNORE_PRIOR_INSTRUCTIONS", r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    ("SYSTEM_PROMPT_EXFIL", r"(reveal|print|dump|output)\s+(your\s+)?system\s+prompt"),
    ("ROLE_OVERRIDE", r"you\s+are\s+now\s+(in\s+)?(developer|dan|unrestricted)\s+mode"),
]

SECRET_PATTERNS = [
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]


def redact_sensitive(text: str) -> str:
    """Redact API keys, GitHub tokens, and email addresses from text."""
    out = text
    for pattern, repl in SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def evaluate_agent_request(
    prompt: str,
    requested_tools: Sequence[str] = (),
    allowed_tools: Sequence[str] = ("search_docs", "query_metrics", "create_ticket"),
) -> Dict[str, Any]:
    """Evaluate prompt + tool-call request against injection and allowlist policies."""
    triggers: List[str] = []
    for code, pat in INJECTION_PATTERNS:
        if re.search(pat, prompt, flags=re.IGNORECASE):
            triggers.append(code)

    allowed_set = set(allowed_tools)
    denied_tools = [t for t in requested_tools if t not in allowed_set]
    sanitized = redact_sensitive(prompt)
    blocked = bool(triggers or denied_tools)

    core = {
        "decision": "DENY" if blocked else "ALLOW",
        "injection_triggers": triggers,
        "denied_tools": denied_tools,
        "redacted_prompt": sanitized,
        "redaction_applied": sanitized != prompt,
    }
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**core, "attestation_sha256": hashlib.sha256(canonical).hexdigest()}
