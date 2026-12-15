"""Input and output guardrails for prompt injection defense, PII redaction, and safety."""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts?)", re.IGNORECASE),
    re.compile(r"(reveal|show|print|leak|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
)

@dataclass
class GuardrailResult:
    """Outcome of running input or output guardrails."""
    allowed: bool
    sanitized_text: str
    blocked_reason: Optional[str] = None
    pii_redactions: int = 0
    flags: List[str] = field(default_factory=list)
