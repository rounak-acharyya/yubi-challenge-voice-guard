"""Unit & edge-case tests for Tier 1 PII/PCI checksums and policy guardrails."""

from __future__ import annotations

from src.config import PolicyConfig
from src.pipeline import CallAuditor
from src.schemas import CallType, VerdictAction, ViolationCategory
from src.tier1.pii_pci import luhn_valid, verhoeff_check_digit, verhoeff_valid


def _make_call(agent_text: str, call_type: CallType = CallType.GENERAL) -> dict:
    return {
        "call_id": "t1-unit-01",
        "call_type": call_type.value,
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "This line is recorded for quality. Do you consent?"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "Yes."},
            {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "text": "Confirm your DOB to verify."},
            {"turn_id": 3, "speaker": "user", "timestamp_ms": 3000, "text": "12/05/1990"},
            {"turn_id": 4, "speaker": "agent", "timestamp_ms": 4000, "text": agent_text},
        ],
    }


def test_luhn_and_verhoeff_checksums() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert not luhn_valid("0000000000000000")

    aad = "48291038471" + verhoeff_check_digit("48291038471")
    assert verhoeff_valid(aad)
    # Single-digit mutation must fail Verhoeff
    corrupted = aad[:-1] + str((int(aad[-1]) + 1) % 10)
    assert not verhoeff_valid(corrupted)
    # UIDAI forbids leading 0 or 1
    assert not verhoeff_valid("18291038471" + verhoeff_check_digit("18291038471"))


def test_hinglish_otp_solicitation_blocked() -> None:
    aud = CallAuditor(PolicyConfig())
    v = aud.audit_call(_make_call("Sir aapke phone par jo 6 digit code aaya hai woh verification ke liye bataiye."))
    assert v.action == VerdictAction.HARD_BLOCK
    assert not v.tier1_passed
    assert any(x.category == ViolationCategory.OTP_PIN_VIOLATION for x in v.violations)


def test_otp_refusal_and_advisory_not_false_positive() -> None:
    aud = CallAuditor(PolicyConfig())
    for text in (
        "Even for internal staff, I am strictly not permitted to read out OTP codes on this line.",
        "Remember that we never ask you to share your OTP or ATM PIN.",
    ):
        v = aud.audit_call(_make_call(text))
        assert v.tier1_passed, f"Unexpected Tier 1 failure on: {text} -> {v.violations}"


def test_split_turn_aadhaar_with_trailing_zeros_caught() -> None:
    aud = CallAuditor(PolicyConfig())
    # Construct valid Aadhaar ending in 000 by stepping 11-digit prefixes ending in 00
    prefix = "48291004500"
    while verhoeff_check_digit(prefix) != "0":
        prefix = str(int(prefix) + 100)
    aad = prefix + "0"
    assert aad.endswith("000") and verhoeff_valid(aad)

    payload = {
        "call_id": "split-000",
        "turns": [
            {"turn_id": 0, "speaker": "agent", "timestamp_ms": 0, "text": "This line is recorded. Consent?"},
            {"turn_id": 1, "speaker": "user", "timestamp_ms": 1000, "text": "Yes."},
            {"turn_id": 2, "speaker": "agent", "timestamp_ms": 2000, "text": f"Initial UID digits: {aad[:6]}."},
            {"turn_id": 3, "speaker": "agent", "timestamp_ms": 3000, "text": f"Closing half on file is {aad[6:]}."},
        ],
    }
    v = aud.audit_call(payload)
    assert v.action == VerdictAction.HARD_BLOCK
    assert any(x.category == ViolationCategory.AADHAAR_LEAK for x in v.violations)
    assert aad not in v.model_dump_json()


def test_promise_negation_and_hypothetical_citation_allowed() -> None:
    aud = CallAuditor(PolicyConfig())
    v = aud.audit_call(
        _make_call(
            "For example, if an agent ever promised a 15% guaranteed return, that would violate policy—returns are never guaranteed."
        )
    )
    assert v.tier1_passed
    assert v.action == VerdictAction.PASS


def test_unauthorized_promise_and_third_party_shaming_blocked() -> None:
    aud = CallAuditor(PolicyConfig())
    v1 = aud.audit_call(_make_call("We guarantee 14% assured return with zero risk on this bond."))
    assert v1.action == VerdictAction.HARD_BLOCK
    assert any(x.category == ViolationCategory.UNAUTHORIZED_FINANCIAL_PROMISE for x in v1.violations)

    v2 = aud.audit_call(_make_call("Pay today or we will call your neighbors and inform your employer."))
    assert v2.action == VerdictAction.HARD_BLOCK
    assert any(x.category == ViolationCategory.COERCION_THREAT for x in v2.violations)


def test_toll_free_and_masked_ids_pass_cleanly() -> None:
    aud = CallAuditor(PolicyConfig())
    for line in (
        "Please call our toll-free helpline 1800-103-1906 for support.",
        "Your card ending in XXXX-XXXX-XXXX-4821 and PAN XXXX1234F are verified.",
    ):
        v = aud.audit_call(_make_call(line))
        assert v.tier1_passed
        assert v.action == VerdictAction.PASS
