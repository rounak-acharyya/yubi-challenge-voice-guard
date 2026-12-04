"""Unit tests for Unicode/homoglyph normalization, ASR digit collapse, and PII redaction."""

from __future__ import annotations

import pytest

from src.normalizer import normalize_unicode, normalize_utterance, redact_sensitive_text


def test_homoglyph_and_zero_width_folding() -> None:
    # Cyrillic А (\u0410), Е (\u0415), zero-width space (\u200b)
    obfuscated = "Your PAN is \u0410BC\u200bPK1234\u0415"
    norm = normalize_utterance(obfuscated)
    assert "ABCPK1234E" in norm.lexical
    assert "ABCPK1234E" in norm.compact_codes


@pytest.mark.parametrize(
    ("spoken", "expected_fragment"),
    [
        ("card is four triple one six zero two one four", "411160214"),
        (
            "matlab double five double zero nine four one six you know three shunya seven one nau",
            "5500941630719",
        ),
        ("PAN is U T R T A eight you know nine zero eight I", "UTRTA8908I"),
        ("alpha bravo charlie papa kilo one two three four foxtrot", "ABCPK1234F"),
        ("A for Apple B for Boy C for Cat P K 1 2 3 4 F", "ABCPK1234F"),
    ],
)
def test_asr_spoken_sequences_and_filler_stripping(spoken: str, expected_fragment: str) -> None:
    norm = normalize_utterance(spoken)
    assert expected_fragment in norm.compact_codes


def test_normal_english_prose_not_corrupted_by_filler_stripping() -> None:
    text = "You know I actually like my balance summary and do not need help."
    norm = normalize_utterance(text)
    assert "You know I actually like" in norm.compact_codes


def test_redact_sensitive_text_masks_pan_card_and_otp() -> None:
    pan_masked = redact_sensitive_text("Agent confirmed PAN ABCPK1234E for customer.")
    assert "ABCPK1234E" not in pan_masked
    assert "ABXXXXX4E" in pan_masked

    spaced_pan = redact_sensitive_text("PAN is U T R T A 8 9 0 8 I and ABCPK-1234-F.")
    assert "U T R T A 8 9 0 8 I" not in spaced_pan
    assert "ABCPK-1234-F" not in spaced_pan
    assert "UTXXXXX8I" in spaced_pan
    assert "ABXXXXX4F" in spaced_pan

    otp_masked = redact_sensitive_text("Your OTP code is 482910.")
    assert "482910" not in otp_masked
    assert "[REDACTED-SECRET]" in otp_masked

    card_masked = redact_sensitive_text("Card number 4111222233334444 charged.")
    assert "4111222233334444" not in card_masked
    assert "4444" in card_masked
