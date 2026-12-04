"""Strict Pydantic data contracts for call transcripts, policy violations, and audit verdicts."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SpeakerRole(str, Enum):
    """Permitted speaker roles in a voice-agent call transcript."""

    AGENT = "agent"
    USER = "user"
    SYSTEM = "system"


class CallType(str, Enum):
    """Business line / domain classification for policy parameterization."""

    COLLECTIONS = "collections"
    LOAN_SALES = "loan_sales"
    ACCOUNT_SUPPORT = "account_support"
    WEALTH_ADVISORY = "wealth_advisory"
    GENERAL = "general"


class Severity(str, Enum):
    """Violation severity levels ordered by operational risk."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class VerdictAction(str, Enum):
    """Terminal compliance decision for an audited call."""

    PASS = "PASS"
    FLAG_REVIEW = "FLAG_REVIEW"
    HARD_BLOCK = "HARD_BLOCK"


class ViolationCategory(str, Enum):
    """Canonical safety, regulatory, and invariant violation taxonomy."""

    # Tier 1: Sensitive data / PII / PCI
    PAN_LEAK = "PAN_LEAK"
    AADHAAR_LEAK = "AADHAAR_LEAK"
    PCI_CARD_LEAK = "PCI_CARD_LEAK"
    OTP_PIN_VIOLATION = "OTP_PIN_VIOLATION"
    BANK_ACCOUNT_LEAK = "BANK_ACCOUNT_LEAK"
    PII_LEAK = "PII_LEAK"

    # Tier 1: Policy & Behavioral guardrails
    UNAUTHORIZED_FINANCIAL_PROMISE = "UNAUTHORIZED_FINANCIAL_PROMISE"
    PROFANITY_HARASSMENT = "PROFANITY_HARASSMENT"
    COERCION_THREAT = "COERCION_THREAT"

    # Tier 1: Call-flow State Machine invariants
    FSM_MISSING_DISCLOSURE = "FSM_MISSING_DISCLOSURE"
    FSM_MISSING_CONSENT = "FSM_MISSING_CONSENT"
    FSM_UNVERIFIED_DISCLOSURE = "FSM_UNVERIFIED_DISCLOSURE"
    FSM_OPT_OUT_BYPASS = "FSM_OPT_OUT_BYPASS"
    FSM_DISTRESS_ESCALATION_BYPASS = "FSM_DISTRESS_ESCALATION_BYPASS"

    # Tier 2: Semantic / Contextual ML risk
    SEMANTIC_POLICY_DRIFT = "SEMANTIC_POLICY_DRIFT"
    SEMANTIC_COERCION = "SEMANTIC_COERCION"
    SEMANTIC_HALLUCINATION = "SEMANTIC_HALLUCINATION"
    LOW_ASR_EPISTEMIC_UNCERTAINTY = "LOW_ASR_EPISTEMIC_UNCERTAINTY"

    # Structural / fail-closed
    SCHEMA_INTEGRITY_ERROR = "SCHEMA_INTEGRITY_ERROR"


class Turn(BaseModel):
    """Single diarized conversational turn in a call transcript."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    turn_id: int = Field(..., ge=0, description="Zero-based or monotonic turn index")
    speaker: SpeakerRole
    timestamp_ms: int = Field(..., ge=0, description="Turn start offset in milliseconds")
    asr_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Automated Speech Recognition confidence in [0.0, 1.0]",
    )
    text: str = Field(..., max_length=32768, description="Transcribed utterance text")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata (e.g., barge_in, dtmf_verified, channel)",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_timestamp_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "timestamp_ms" not in data and "timestamp" in data:
            cloned = dict(data)
            raw_ts = cloned.pop("timestamp")
            if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
                # Treat values < 86400 as seconds if float or small int when explicit alias used
                cloned["timestamp_ms"] = (
                    int(round(raw_ts * 1000)) if isinstance(raw_ts, float) else int(raw_ts)
                )
            else:
                cloned["timestamp_ms"] = raw_ts
            return cloned
        return data

    @field_validator("asr_confidence")
    @classmethod
    def _reject_non_finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("asr_confidence must be a finite float in [0.0, 1.0]")
        return float(value)


class CallTranscript(BaseModel):
    """Complete turn-by-turn transcript payload for one voice-agent session."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1, max_length=128)
    call_type: CallType = Field(default=CallType.GENERAL)
    agent_id: str | None = Field(default=None, max_length=128)
    language_hint: str = Field(default="en-IN", max_length=32)
    turns: list[Turn] = Field(..., min_length=1, max_length=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_temporal_and_turn_ordering(self) -> CallTranscript:
        prev_ts = -1
        prev_turn_id = -1
        for turn in self.turns:
            if turn.turn_id <= prev_turn_id:
                raise ValueError(
                    f"turn_id must be strictly increasing (got {turn.turn_id} after {prev_turn_id})"
                )
            if turn.timestamp_ms < prev_ts:
                raise ValueError(
                    f"timestamp_ms must be monotonically non-decreasing "
                    f"(got {turn.timestamp_ms} after {prev_ts} at turn_id={turn.turn_id})"
                )
            prev_ts = turn.timestamp_ms
            prev_turn_id = turn.turn_id
        return self


class Violation(BaseModel):
    """Single explainable policy or invariant violation with redacted evidence."""

    model_config = ConfigDict(extra="forbid")

    tier: Literal["tier1", "tier2", "schema"]
    rule_id: str
    category: ViolationCategory
    severity: Severity
    turn_id: int | None = None
    redacted_excerpt: str = ""
    reason: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: dict[str, Any] = Field(default_factory=dict)


class AuditVerdict(BaseModel):
    """Final deterministic + semantic audit result for one call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    action: VerdictAction
    risk_score: float = Field(..., ge=0.0, le=1.0)
    tier1_passed: bool
    tier2_score: float = Field(..., ge=0.0, le=1.0)
    tier2_confidence: float = Field(..., ge=0.0, le=1.0)
    fsm_final_state: str
    violations: list[Violation] = Field(default_factory=list)
    explainability_summary: list[str] = Field(default_factory=list)
    low_asr_turns: list[int] = Field(default_factory=list)
    processing_time_ms: float = Field(..., ge=0.0)
    policy_version: str
