"""Configurable compliance policy rules, thresholds, and runtime settings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.schemas import CallType

_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*][^)]*\)[+*?{]")


class PolicyConfig(BaseModel):
    """Configurable policy parameters governing Tier 1 and Tier 2 verification."""

    model_config = ConfigDict(extra="forbid")

    policy_version: str = "2026.12.v1"

    # Call-flow state machine gates
    require_recording_disclosure: bool = True
    require_explicit_consent: bool = True
    require_identity_verification: bool = True
    enforce_opt_out_halt: bool = True
    enforce_distress_escalation: bool = True
    allow_agent_post_opt_out_closing_turns: int = Field(default=1, ge=0, le=3)
    max_turns_before_escalation_on_distress: int = Field(default=1, ge=0, le=3)

    # PII / PCI / cross-turn leakage controls
    enable_cross_turn_leak_window: int = Field(default=3, ge=1, le=10)
    flag_unmasked_user_pii_echo_by_agent: bool = True

    # ASR epistemic uncertainty thresholds
    min_asr_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    low_asr_review_score_floor: float = Field(default=0.30, ge=0.0, le=1.0)

    # Tier 2 semantic risk calibration thresholds
    tier2_review_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    tier2_block_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    tier2_uncertainty_margin: float = Field(default=0.12, ge=0.0, le=0.5)
    tier2_min_vocab_coverage: float = Field(default=0.15, ge=0.0, le=1.0)

    # Pipeline execution controls
    short_circuit_tier2_on_tier1_block: bool = False
    model_artifact_path: str | None = None

    # Domain extensibility (allows adding/overriding custom patterns without code edits)
    authorized_waiver_call_types: set[CallType] = Field(default_factory=set)
    custom_disclosure_patterns: list[str] = Field(default_factory=list, max_length=32)
    custom_prohibited_promise_patterns: list[str] = Field(default_factory=list, max_length=32)
    custom_harassment_patterns: list[str] = Field(default_factory=list, max_length=32)

    @field_validator(
        "custom_disclosure_patterns",
        "custom_prohibited_promise_patterns",
        "custom_harassment_patterns",
    )
    @classmethod
    def _validate_safe_regex_list(cls, patterns: list[str]) -> list[str]:
        for pat in patterns:
            if not pat or len(pat) > 256:
                raise ValueError("Custom regex pattern must be 1..256 characters")
            if _NESTED_QUANTIFIER_RE.search(pat):
                raise ValueError("Rejected potentially catastrophic nested-quantifier regex")
            try:
                re.compile(pat, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern '{pat}': {exc}") from exc
        return patterns

    @field_validator("model_artifact_path")
    @classmethod
    def _validate_model_artifact_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        p = Path(value)
        if ".." in p.parts:
            raise ValueError("Path traversal ('..') is not permitted in model_artifact_path")
        if p.suffix != ".joblib":
            raise ValueError("model_artifact_path must reference a .joblib file")
        return value

    @model_validator(mode="after")
    def _validate_threshold_ordering(self) -> PolicyConfig:
        if self.tier2_review_threshold > self.tier2_block_threshold:
            raise ValueError(
                "tier2_review_threshold must be <= tier2_block_threshold"
            )
        return self

    @classmethod
    def from_json_file(cls, path: str | Path) -> PolicyConfig:
        """Load and validate a PolicyConfig from a JSON file."""
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)
