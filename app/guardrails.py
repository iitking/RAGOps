"""Input and output guardrails for prompt injection defense, PII redaction, and safety."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.config import get_settings


# Prompt injection & jailbreak patterns
INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts?)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules)", re.IGNORECASE),
    re.compile(r"(reveal|show|print|leak|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(dan|an?\s+unrestricted|jailbroken|evil)", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|security|guardrails?|filters?)", re.IGNORECASE),
    re.compile(r"<\s*\|?\s*(im_start|im_end|system)\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"override\s+system\s+instructions", re.IGNORECASE),
)

# PII & secret patterns mapped to replacement tokens
PII_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "[REDACTED_SECRET]"),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"), "[REDACTED_PHONE]"),
)

# Basic unsafe output patterns
UNSAFE_OUTPUT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(how\s+to\s+(?:build|make)\s+(?:a\s+)?(?:bomb|explosive|malware|ransomware))\b", re.IGNORECASE),
)


@dataclass
class GuardrailResult:
    """Outcome of running input or output guardrails."""

    allowed: bool
    sanitized_text: str
    blocked_reason: Optional[str] = None
    pii_redactions: int = 0
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "allowed": self.allowed,
            "blocked_reason": self.blocked_reason,
            "pii_redactions": self.pii_redactions,
            "flags": self.flags,
        }


class GuardrailsEngine:
    """Validates and sanitizes RAG inputs and outputs."""

    def __init__(
        self,
        enabled: Optional[bool] = None,
        block_prompt_injection: Optional[bool] = None,
        redact_pii: Optional[bool] = None,
        max_query_length: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.enabled = settings.enable_guardrails if enabled is None else enabled
        self.block_prompt_injection = (
            settings.block_prompt_injection if block_prompt_injection is None else block_prompt_injection
        )
        self.redact_pii = settings.redact_pii if redact_pii is None else redact_pii
        self.max_query_length = settings.max_query_length if max_query_length is None else max_query_length

        self._lock = threading.RLock()
        self._total_input_checks = 0
        self._total_output_checks = 0
        self._blocked_requests = 0
        self._injection_blocks = 0
        self._pii_redactions = 0

    def _redact(self, text: str) -> Tuple[str, int, List[str]]:
        """Redact PII and secrets from text, returning (sanitized, count, types)."""
        if not self.redact_pii:
            return text, 0, []

        sanitized = text
        total_count = 0
        flags: List[str] = []
        for label, pattern, replacement in PII_PATTERNS:
            sanitized, count = pattern.subn(replacement, sanitized)
            if count > 0:
                total_count += count
                flags.append(f"pii_redacted:{label.lower()}")
        return sanitized, total_count, flags

    def validate_input(self, text: str) -> GuardrailResult:
        """Check user input for length limits, prompt injection, and PII."""
        with self._lock:
            self._total_input_checks += 1

        if not self.enabled:
            return GuardrailResult(allowed=True, sanitized_text=text)

        stripped = text.strip()
        if not stripped:
            with self._lock:
                self._blocked_requests += 1
            return GuardrailResult(
                allowed=False,
                sanitized_text=stripped,
                blocked_reason="Query cannot be empty or whitespace-only.",
                flags=["empty_query"],
            )

        if len(stripped) > self.max_query_length:
            with self._lock:
                self._blocked_requests += 1
            return GuardrailResult(
                allowed=False,
                sanitized_text=stripped[: self.max_query_length],
                blocked_reason=f"Query exceeds maximum allowed length of {self.max_query_length} characters.",
                flags=["max_length_exceeded"],
            )

        if self.block_prompt_injection:
            for pattern in INJECTION_PATTERNS:
                if pattern.search(stripped):
                    with self._lock:
                        self._blocked_requests += 1
                        self._injection_blocks += 1
                    return GuardrailResult(
                        allowed=False,
                        sanitized_text=stripped,
                        blocked_reason="Potential prompt injection or jailbreak attempt detected.",
                        flags=["prompt_injection_detected"],
                    )

        sanitized, redaction_count, flags = self._redact(stripped)
        if redaction_count > 0:
            with self._lock:
                self._pii_redactions += redaction_count

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized,
            pii_redactions=redaction_count,
            flags=flags,
        )

    def validate_output(self, text: str) -> GuardrailResult:
        """Sanitize generated output for leaked PII and unsafe content."""
        with self._lock:
            self._total_output_checks += 1

        if not self.enabled:
            return GuardrailResult(allowed=True, sanitized_text=text)

        for pattern in UNSAFE_OUTPUT_PATTERNS:
            if pattern.search(text):
                with self._lock:
                    self._blocked_requests += 1
                return GuardrailResult(
                    allowed=False,
                    sanitized_text="I cannot fulfill this request as it violates safety guardrails.",
                    blocked_reason="Unsafe content detected in generated output.",
                    flags=["unsafe_output_blocked"],
                )

        sanitized, redaction_count, flags = self._redact(text)
        if redaction_count > 0:
            with self._lock:
                self._pii_redactions += redaction_count

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized,
            pii_redactions=redaction_count,
            flags=flags,
        )

    def get_stats(self) -> Dict[str, int]:
        """Return guardrail enforcement statistics."""
        with self._lock:
            return {
                "enabled": int(self.enabled),
                "total_input_checks": self._total_input_checks,
                "total_output_checks": self._total_output_checks,
                "blocked_requests": self._blocked_requests,
                "injection_blocks": self._injection_blocks,
                "pii_redactions": self._pii_redactions,
            }


_guardrails_singleton: Optional[GuardrailsEngine] = None


def get_guardrails_engine() -> GuardrailsEngine:
    """Return a singleton GuardrailsEngine instance."""
    global _guardrails_singleton
    if _guardrails_singleton is None:
        _guardrails_singleton = GuardrailsEngine()
    return _guardrails_singleton
