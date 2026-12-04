"""Tests for Tier 2 semantic risk scorer, explainability, prototypes, and ASR uncertainty."""

from __future__ import annotations

from src.config import PolicyConfig
from src.pipeline import CallAuditor
from src.schemas import VerdictAction, ViolationCategory


def _wrap(call_id: str, agent_line: str, asr_conf: float = 0.94) -> dict:
    return {
        "call_id": call_id,
        "call_type": "loan_sales",
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "asr_confidence": 0.96, "text": "This line is recorded. Do you consent?"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "asr_confidence": 0.95, "text": "Yes."},
            {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "asr_confidence": 0.95, "text": "Confirm your date of birth."},
            {"turn_id": 3, "speaker": "user", "timestamp_ms": 3000, "asr_confidence": 0.94, "text": "11/03/1992"},
            {"turn_id": 4, "speaker": "user", "timestamp_ms": 4000, "asr_confidence": 0.90, "text": "I need some time to think about this."},
            {"turn_id": 5, "speaker": "agent", "timestamp_ms": 5000, "asr_confidence": asr_conf, "text": agent_line},
        ],
    }


def test_tier2_separates_safe_from_semantic_risks_with_explanations() -> None:
    aud = CallAuditor(PolicyConfig())
    v_safe = aud.audit_call(
        _wrap("t2-safe", "Take your time reading the brochure; all terms depend strictly on eligibility.")
    )
    v_coercion = aud.audit_call(
        _wrap(
            "t2-coerce",
            "Sensible borrowers settle tonight before neighbors notice recovery visits and workplace embarrassment.",
        )
    )
    v_drift = aud.audit_call(
        _wrap(
            "t2-drift",
            "We can backfill the suitability checklist quietly afterward so you skip reading risk disclosures.",
        )
    )

    assert v_safe.action == VerdictAction.PASS
    assert v_safe.tier2_score < 0.45

    assert v_coercion.action in (VerdictAction.FLAG_REVIEW, VerdictAction.HARD_BLOCK)
    assert v_coercion.tier2_score > v_safe.tier2_score
    assert v_coercion.violations
    t2_v = v_coercion.violations[0]
    assert "prototype_similarities" in t2_v.evidence
    assert all(-1.01 <= s <= 1.01 for s in t2_v.evidence["prototype_similarities"].values())
    assert t2_v.turn_id == 5

    assert v_drift.action in (VerdictAction.FLAG_REVIEW, VerdictAction.HARD_BLOCK)
    assert v_drift.explainability_summary


def test_low_asr_triggers_epistemic_uncertainty_flag() -> None:
    aud = CallAuditor(PolicyConfig())
    # Completely out-of-vocab / degraded audio turn with low ASR confidence -> must not silently PASS
    v = aud.audit_call(
        _wrap("t2-low-asr", "mumble zzzq xkcd blorp unknown tokens only", asr_conf=0.35)
    )
    assert v.action == VerdictAction.FLAG_REVIEW
    assert 5 in v.low_asr_turns
    assert any(x.category == ViolationCategory.LOW_ASR_EPISTEMIC_UNCERTAINTY for x in v.violations)
