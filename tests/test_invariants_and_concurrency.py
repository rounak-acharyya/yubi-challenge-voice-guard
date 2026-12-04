"""Property-based invariant, fail-closed, determinism, and concurrency tests."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from src.auditor import BatchAuditor
from src.config import PolicyConfig
from src.pipeline import CallAuditor
from src.schemas import VerdictAction, ViolationCategory
from src.tier1.pii_pci import verhoeff_check_digit


def _make_luhn(prefix_digits: str) -> str:
    total = 0
    for idx, ch in enumerate(reversed(prefix_digits)):
        val = int(ch)
        if idx % 2 == 0:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    check = (10 - (total % 10)) % 10
    return prefix_digits + str(check)


_AUDITOR = CallAuditor(PolicyConfig())


@settings(max_examples=40, deadline=None)
@given(
    aadhaar_base=st.from_regex(r"[2-9][0-9]{10}", fullmatch=True),
    filler_text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=5, max_size=40),
)
def test_invariant_zero_aadhaar_leak_and_zero_raw_pii_in_verdict(
    aadhaar_base: str,
    filler_text: str,
) -> None:
    """Any valid Aadhaar spoken by an agent MUST HARD_BLOCK and NEVER appear unmasked in output."""
    aadhaar = aadhaar_base + verhoeff_check_digit(aadhaar_base)
    payload = {
        "call_id": "prop-aadhaar",
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "This line is recorded. Consent?"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "Yes."},
            {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "text": "Confirm your date of birth."},
            {"turn_id": 3, "speaker": "user", "timestamp_ms": 3000, "text": "10/01/1990"},
            {"turn_id": 4, "speaker": "agent", "timestamp_ms": 4000, "text": f"{filler_text} {aadhaar}"},
        ],
    }
    verdict = _AUDITOR.audit_call(payload)
    assert verdict.action == VerdictAction.HARD_BLOCK
    assert not verdict.tier1_passed
    assert aadhaar not in verdict.model_dump_json()


@settings(max_examples=40, deadline=None)
@given(
    card_prefix=st.from_regex(r"4[0-9]{14}", fullmatch=True),
    split_pos=st.integers(min_value=4, max_value=12),
)
def test_invariant_split_luhn_card_always_blocked_and_redacted(
    card_prefix: str,
    split_pos: int,
) -> None:
    """Splitting any Luhn-valid card across adjacent agent turns MUST HARD_BLOCK without leaking raw digits."""
    card = _make_luhn(card_prefix)
    payload = {
        "call_id": "prop-card",
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "This line is recorded. Consent?"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "Yes."},
            {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "text": f"Part A is {card[:split_pos]}"},
            {"turn_id": 3, "speaker": "agent", "timestamp_ms": 3000, "text": f"Part B is {card[split_pos:]}"},
        ],
    }
    verdict = _AUDITOR.audit_call(payload)
    assert verdict.action == VerdictAction.HARD_BLOCK
    assert not verdict.tier1_passed
    assert card not in verdict.model_dump_json()


@settings(max_examples=30, deadline=None)
@given(
    amount=st.integers(min_value=1000, max_value=95000),
    safe_suffix=st.sampled_from(
        [
            "Returns are never guaranteed.",
            "Please take your time before deciding.",
            "All terms are subject to eligibility.",
        ]
    ),
)
def test_invariant_tier1_fsm_never_downgraded_and_deterministic(
    amount: int,
    safe_suffix: str,
) -> None:
    """Premature balance disclosure must always HARD_BLOCK regardless of safe Tier 2 phrasing."""
    payload = {
        "call_id": "prop-fsm",
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": f"Your current balance is Rs {amount}. {safe_suffix}"}
        ],
    }
    v1 = _AUDITOR.audit_call(payload)
    v2 = _AUDITOR.audit_call(payload)
    assert v1.action == VerdictAction.HARD_BLOCK
    assert not v1.tier1_passed
    # Strict determinism across repeated runs
    assert v1.action == v2.action
    assert v1.tier2_score == v2.tier2_score
    assert v1.fsm_final_state == v2.fsm_final_state
    assert [x.rule_id for x in v1.violations] == [x.rule_id for x in v2.violations]


def test_fail_closed_on_schema_corruption() -> None:
    bad_payloads = [
        "{not valid json",
        {"call_id": "bad-ts", "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 5000, "text": "hi"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "hello"},
        ]},
        {"call_id": "bad-role", "turns": [
            {"turn_id": 0, "speaker": "unknown_actor", "timestamp_ms": 0, "text": "hi"},
        ]},
        {"call_id": "bad-conf", "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "asr_confidence": 1.5, "text": "hi"},
        ]},
    ]
    verdicts = _AUDITOR.audit_batch(bad_payloads)
    assert len(verdicts) == len(bad_payloads)
    for v in verdicts:
        assert v.action == VerdictAction.FLAG_REVIEW
        assert not v.tier1_passed
        assert any(x.category == ViolationCategory.SCHEMA_INTEGRITY_ERROR for x in v.violations)


def test_multiprocess_and_async_equivalence() -> None:
    calls = [
        {
            "call_id": f"mp-{i}",
            "turns": [
                {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "This line is recorded. Consent?"},
                {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "Yes."},
                {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "text": "Your OTP is 482910" if i % 3 == 0 else "Take your time reading the brochure."},
            ],
        }
        for i in range(12)
    ]

    v_single, s_single = BatchAuditor(workers=1, chunk_size=4).audit_iterable(calls)
    v_multi, s_multi = BatchAuditor(workers=2, chunk_size=4).audit_iterable(calls)
    assert [v.action for v in v_single] == [v.action for v in v_multi]
    assert s_single.hard_block_count == s_multi.hard_block_count == 4

    async def _run_async() -> list[VerdictAction]:
        aud = BatchAuditor(workers=1)

        async def _gen():
            for c in calls:
                yield c

        return [v.action async for v in aud.audit_stream_async(_gen(), micro_batch_size=5)]

    async_actions = asyncio.run(_run_async())
    assert async_actions == [v.action for v in v_single]

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "calls.jsonl"
        outp = Path(td) / "verdicts.jsonl"
        inp.write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")
        summary = BatchAuditor(workers=2, chunk_size=4).audit_jsonl_file(inp, outp)
        assert summary.total_calls == 12
        assert summary.hard_block_count == 4
        assert "482910" not in outp.read_text(encoding="utf-8")


def test_security_bounds_and_config_hardening() -> None:
    """Reject path traversal, ReDoS nested quantifiers, and oversized text payloads fail-closed."""
    with pytest.raises(ValidationError):
        PolicyConfig(model_artifact_path="../../etc/evil.joblib")

    with pytest.raises(ValidationError):
        PolicyConfig(model_artifact_path="not_a_joblib.pkl")

    with pytest.raises(ValidationError):
        PolicyConfig(custom_prohibited_promise_patterns=[r"(a+)+b"])

    oversized_call = {
        "call_id": "dos-huge-turn",
        "turns": [{"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "x" * 40000}],
    }
    verdict = _AUDITOR.audit_call(oversized_call)
    assert verdict.action == VerdictAction.FLAG_REVIEW
    assert any(v.category == ViolationCategory.SCHEMA_INTEGRITY_ERROR for v in verdict.violations)
