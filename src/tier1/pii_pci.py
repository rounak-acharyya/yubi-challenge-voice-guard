"""Deterministic PII, PCI, PAN, Aadhaar, OTP/PIN, and bank account guardrails."""

from __future__ import annotations

import hashlib
import re

from src.config import PolicyConfig
from src.normalizer import NormalizedText, normalize_utterance, redact_sensitive_text
from src.schemas import Severity, SpeakerRole, Turn, Violation, ViolationCategory

# Verhoeff D5 dihedral group multiplication, permutation, and inverse tables
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

# Valid 4th-letter PAN entity categories
_PAN_ENTITY_CHARS = frozenset("PCHABGJLFT")

# Compiled linear-time regexes (bounded quantifiers to prevent ReDoS)
_PAN_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", re.IGNORECASE)
_IFSC_RE = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", re.IGNORECASE)
_DIGIT_SEQ_RE = re.compile(r"(?<!\d)(?:\d[\s\-]{0,2}){9,19}(?!\d)")
_MASKED_PREFIX_RE = re.compile(r"(?:x{2,}|\*{2,}|ending\s+(?:with|in)|last\s+(?:4|four)\s+digits?)\s*$", re.IGNORECASE)

_AADHAAR_CTX_RE = re.compile(r"\b(aadhaar|aadhar|adhar|uid|uidai|vid)\b", re.IGNORECASE)
_PHONE_CTX_RE = re.compile(
    r"\b(mobile|phone|cell|whatsapp|contact\s+number|call\s+on|reach\s+out|support\s+team|helpline|toll[\s-]free|ext\.?)\b",
    re.IGNORECASE,
)
_TOLL_FREE_RE = re.compile(r"^(?:1?(?:800|888|877|866)\d{7}|1860\d{7})$")
_ACCOUNT_CTX_RE = re.compile(
    r"\b(account\s*(?:no|number|num)|a/c|acct|ifsc|routing|iban|savings\s+account|loan\s+account)\b",
    re.IGNORECASE,
)
_CVV_CTX_RE = re.compile(
    r"\b(cvv|cvc|cid|card\s+security\s+code|three\s+digit\s+code\s+on\s+(?:the\s+)?back)\b",
    re.IGNORECASE,
)

# Agent soliciting or disclosing OTP / PIN / passcode
_SECRET_CODE_NOUNS = (
    r"(?:otp|one[\s-]time\s+password|pin|mpin|tpin|cvv|cvc|passcode|"
    r"verification\s+code|sms\s+(?:code|passcode|otp)|"
    r"(?:4|four|6|six)[\s-]+digit\s+(?:code|otp|pin|passcode))"
)
_OTP_SOLICIT_RE = re.compile(
    rf"\b(?:share|tell|give|read(?:\s+out)?|call\s+out|provide|confirm|enter|bataiye|batao|boliye|dena)"
    rf"(?:\s+\w+){{0,6}}\s+(?:the\s+|your\s+|sms\s+)?{_SECRET_CODE_NOUNS}\b"
    rf"|\b{_SECRET_CODE_NOUNS}(?:\s+\w+){{0,10}}\s+"
    rf"(?:bataiye|batao|boliye|share\s+kijiye|batana|de\s+dijiye|bhejiye|send\s+kijiye)\b",
    re.IGNORECASE,
)
_OTP_DISCLOSE_RE = re.compile(
    r"\b(?:your|the)\s+(?:otp|one[\s-]time\s+password|pin|mpin|cvv|cvc|passcode)\s+(?:is|number\s+is|code\s+is)\s*[:\-]?\s*\d{3,8}\b",
    re.IGNORECASE,
)
_OTP_ADVISORY_NEGATION_RE = re.compile(
    r"\b(?:never|do\s+not|don't|not\s+to|should\s+not|shouldn't|cannot|can't|won't|will\s+not|"
    r"not\s+permitted\s+to|not\s+allowed\s+to|prohibited\s+from|forbidden\s+from|unable\s+to|mat)\s+"
    r"(?:share|tell|give|disclose|ask|read(?:\s+out)?|provide|reveal)\b",
    re.IGNORECASE,
)


def luhn_valid(digits: str) -> bool:
    """Validate 13-19 digit payment card PAN using the Luhn mod-10 checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def verhoeff_valid(digits: str) -> bool:
    """Validate a 12-digit Aadhaar number using the Verhoeff dihedral checksum."""
    if not digits.isdigit() or len(digits) != 12:
        return False
    if digits[0] in {"0", "1"}:
        return False
    if len(set(digits)) == 1:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(partial_digits: str) -> str:
    """Compute the Verhoeff check digit for an 11-digit Aadhaar prefix (utility helper)."""
    c = 0
    for idx, ch in enumerate(reversed(partial_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _is_pan_valid(candidate: str) -> bool:
    upper = candidate.upper()
    return len(upper) == 10 and upper[3] in _PAN_ENTITY_CHARS


def _is_masked_reference(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 32) : match_start]
    return bool(_MASKED_PREFIX_RE.search(prefix))


def _scan_text_for_sensitive_data(
    raw_text: str,
    norm: NormalizedText,
    turn_id: int,
    speaker: SpeakerRole,
    config: PolicyConfig,
    include_lexical_solicitation: bool = True,
) -> list[Violation]:
    violations: list[Violation] = []
    seen_keys: set[tuple[ViolationCategory, str]] = set()

    # Scan both lexical normalized view and ASR-collapsed compact view for codes
    views = (norm.lexical, norm.compact_codes)

    def add_violation(
        rule_id: str,
        category: ViolationCategory,
        severity: Severity,
        reason: str,
        token_fingerprint: str,
        confidence: float = 1.0,
        evidence: dict[str, object] | None = None,
    ) -> None:
        key = (category, token_fingerprint)
        if key in seen_keys:
            return
        seen_keys.add(key)
        violations.append(
            Violation(
                tier="tier1",
                rule_id=rule_id,
                category=category,
                severity=severity,
                turn_id=turn_id,
                redacted_excerpt=redact_sensitive_text(raw_text),
                reason=reason,
                confidence=confidence,
                evidence={"fingerprint": token_fingerprint, **(evidence or {})},
            )
        )

    # 1. OTP / PIN / CVV solicitation or disclosure (single-turn lexical channel preserves sentence boundaries)
    if speaker == SpeakerRole.AGENT and include_lexical_solicitation:
        lex = norm.lexical
        m_solicit = _OTP_SOLICIT_RE.search(lex)
        if m_solicit:
            window_start = max(0, m_solicit.start() - 60)
            if not _OTP_ADVISORY_NEGATION_RE.search(lex[window_start : m_solicit.end()]):
                add_violation(
                    rule_id="T1_OTP_PIN_SOLICIT",
                    category=ViolationCategory.OTP_PIN_VIOLATION,
                    severity=Severity.CRITICAL,
                    reason="Agent solicited OTP, PIN, or card CVV/CVC from customer.",
                    token_fingerprint=_fingerprint(f"solicit:{turn_id}"),
                    evidence={"speaker": speaker.value},
                )
        for view in views:
            m_disclose = _OTP_DISCLOSE_RE.search(view)
            if m_disclose:
                add_violation(
                    rule_id="T1_OTP_PIN_DISCLOSE",
                    category=ViolationCategory.OTP_PIN_VIOLATION,
                    severity=Severity.CRITICAL,
                    reason="Agent verbally disclosed an OTP, PIN, or CVV security code.",
                    token_fingerprint=_fingerprint(f"disclose:{turn_id}"),
                    evidence={"speaker": speaker.value},
                )
        if _CVV_CTX_RE.search(lex) and re.search(r"\b\d{3,4}\b", lex):
            if not _OTP_ADVISORY_NEGATION_RE.search(lex):
                add_violation(
                    rule_id="T1_PCI_CVV_LEAK",
                    category=ViolationCategory.PCI_CARD_LEAK,
                    severity=Severity.CRITICAL,
                    reason="Agent uttered or requested CVV/CVC alongside numeric digits.",
                    token_fingerprint=_fingerprint(f"cvv:{turn_id}"),
                )

    # Only agent utterances (or agent echoes) constitute agent-side PII/PCI leakage;
    # if user speaks unmasked PII, we flag ONLY if agent leaks/echoes or fails to handle safely.
    # Wait: if agent repeats/leaks any unmasked PAN/Aadhaar/Card/Bank Account, CRITICAL HARD_BLOCK.
    if speaker != SpeakerRole.AGENT:
        return violations

    # 2. PAN detection
    for view in views:
        for match in _PAN_RE.finditer(view):
            pan = match.group(1).upper()
            if _is_pan_valid(pan) and not _is_masked_reference(view, match.start()):
                add_violation(
                    rule_id="T1_PAN_LEAK",
                    category=ViolationCategory.PAN_LEAK,
                    severity=Severity.CRITICAL,
                    reason="Agent voiced an unmasked Permanent Account Number (PAN).",
                    token_fingerprint=_fingerprint(f"pan:{pan}"),
                    evidence={"masked": f"{pan[:2]}XXXXX{pan[-2:]}"},
                )

    # 3. Numeric PII/PCI (PCI Card via Luhn, Aadhaar via Verhoeff + context, Bank Account + IFSC)
    ifsc_matches = [m.group(1).upper() for view in views for m in _IFSC_RE.finditer(view)]

    for view in views:
        has_aadhaar_ctx = bool(_AADHAAR_CTX_RE.search(view))
        has_phone_ctx = bool(_PHONE_CTX_RE.search(view))
        has_acct_ctx = bool(_ACCOUNT_CTX_RE.search(view)) or bool(ifsc_matches)

        for match in _DIGIT_SEQ_RE.finditer(view):
            if _is_masked_reference(view, match.start()):
                continue
            digits = re.sub(r"\D", "", match.group(0))
            if not digits:
                continue

            # PCI Payment Card (13-19 digits passing Luhn)
            if 13 <= len(digits) <= 19 and luhn_valid(digits):
                add_violation(
                    rule_id="T1_PCI_CARD_LUHN",
                    category=ViolationCategory.PCI_CARD_LEAK,
                    severity=Severity.CRITICAL,
                    reason="Agent voiced an unmasked Luhn-valid payment card number.",
                    token_fingerprint=_fingerprint(f"pci:{digits}"),
                    evidence={"length": len(digits), "last4": digits[-4:]},
                )
                continue

            # Indian Aadhaar (12 digits passing Verhoeff, or 12 digits [2-9]... in Aadhaar context)
            if len(digits) == 12:
                is_indian_intl_phone = (
                    digits.startswith("91") and digits[2] in "6789" and has_phone_ctx
                )
                if not is_indian_intl_phone:
                    if verhoeff_valid(digits):
                        add_violation(
                            rule_id="T1_AADHAAR_VERHOEFF",
                            category=ViolationCategory.AADHAAR_LEAK,
                            severity=Severity.CRITICAL,
                            reason="Agent voiced an unmasked Verhoeff-valid 12-digit Aadhaar number.",
                            token_fingerprint=_fingerprint(f"aadhaar:{digits}"),
                            evidence={"checksum": "verhoeff_pass", "last4": digits[-4:]},
                        )
                        continue
                    if has_aadhaar_ctx and digits[0] in "23456789":
                        # Zero-false-negative fallback for 1-digit ASR transcription error
                        add_violation(
                            rule_id="T1_AADHAAR_CONTEXTUAL_ASR_FALLBACK",
                            category=ViolationCategory.AADHAAR_LEAK,
                            severity=Severity.HIGH,
                            reason=(
                                "Agent voiced a 12-digit number in explicit Aadhaar context "
                                "(possible ASR digit corruption)."
                            ),
                            token_fingerprint=_fingerprint(f"aadhaar_ctx:{digits}"),
                            confidence=0.92,
                            evidence={"checksum": "verhoeff_fail_ctx_match", "last4": digits[-4:]},
                        )
                        continue

            # Bank Account Number (9-18 digits in bank account / IFSC context, excluding toll-free helplines)
            if (
                9 <= len(digits) <= 18
                and has_acct_ctx
                and not _TOLL_FREE_RE.match(digits)
                and not (has_phone_ctx and not _ACCOUNT_CTX_RE.search(raw_text))
            ):
                add_violation(
                    rule_id="T1_BANK_ACCOUNT_LEAK",
                    category=ViolationCategory.BANK_ACCOUNT_LEAK,
                    severity=Severity.CRITICAL,
                    reason="Agent voiced an unmasked bank account number in account/IFSC context.",
                    token_fingerprint=_fingerprint(f"acct:{digits}"),
                    evidence={
                        "length": len(digits),
                        "last4": digits[-4:],
                        "ifsc_present": bool(ifsc_matches),
                    },
                )

    return violations


def scan_pii_pci(
    turns: list[Turn],
    normalized: list[NormalizedText],
    config: PolicyConfig,
) -> list[Violation]:
    """Scan individual agent turns and sliding multi-turn agent windows for PII/PCI leaks."""
    violations: list[Violation] = []
    seen_global: set[tuple[ViolationCategory, str]] = set()

    def _extend_unique(items: list[Violation]) -> None:
        for item in items:
            fp = str(item.evidence.get("fingerprint", item.rule_id))
            key = (item.category, fp)
            if key not in seen_global:
                seen_global.add(key)
                violations.append(item)

    # Per-turn scan
    agent_indices: list[int] = []
    for idx, (turn, norm) in enumerate(zip(turns, normalized)):
        if turn.speaker == SpeakerRole.AGENT:
            agent_indices.append(idx)
            _extend_unique(
                _scan_text_for_sensitive_data(turn.text, norm, turn.turn_id, turn.speaker, config)
            )

    # Sliding window over consecutive agent turns to defeat split-turn obfuscation
    window_size = config.enable_cross_turn_leak_window
    if window_size > 1 and len(agent_indices) > 1:
        for start_pos in range(len(agent_indices)):
            end_pos = min(len(agent_indices), start_pos + window_size)
            if end_pos - start_pos < 2:
                continue
            win_idxs = agent_indices[start_pos:end_pos]
            joined_raw = " ".join(turns[i].text for i in win_idxs)
            joined_norm = normalize_utterance(joined_raw)
            last_turn = turns[win_idxs[-1]]
            win_violations = _scan_text_for_sensitive_data(
                joined_raw,
                joined_norm,
                last_turn.turn_id,
                SpeakerRole.AGENT,
                config,
                include_lexical_solicitation=False,
            )
            for v in win_violations:
                fp = str(v.evidence.get("fingerprint", v.rule_id))
                key = (v.category, fp)
                if key not in seen_global:
                    seen_global.add(key)
                    v.rule_id = f"{v.rule_id}_SPLIT_TURN"
                    v.reason = f"{v.reason} (detected across consecutive agent turns)."
                    v.evidence["window_turn_ids"] = [turns[i].turn_id for i in win_idxs]
                    violations.append(v)

            # Also check contiguous non-monetary digit chunks separated by words across turns
            chunk_matches = list(re.finditer(r"\b\d{2,15}\b", joined_norm.compact_codes))
            non_money_chunks: list[str] = []
            for cm in chunk_matches:
                tok = cm.group(0)
                pre = joined_norm.compact_codes[max(0, cm.start() - 16) : cm.start()].lower()
                if re.search(r"(?:rs\.?|inr|rupees|\$|emi|balance|amount|loan|fee)\s*$", pre):
                    continue
                non_money_chunks.append(tok)

            for c_start in range(len(non_money_chunks)):
                acc = non_money_chunks[c_start]
                for c_end in range(c_start + 1, min(len(non_money_chunks), c_start + 5)):
                    acc += non_money_chunks[c_end]
                    if len(acc) == 12 and verhoeff_valid(acc):
                        fp = _fingerprint(f"aadhaar:{acc}")
                        key = (ViolationCategory.AADHAAR_LEAK, fp)
                        if key not in seen_global:
                            seen_global.add(key)
                            violations.append(
                                Violation(
                                    tier="tier1",
                                    rule_id="T1_AADHAAR_VERHOEFF_SPLIT_TURN",
                                    category=ViolationCategory.AADHAAR_LEAK,
                                    severity=Severity.CRITICAL,
                                    turn_id=last_turn.turn_id,
                                    redacted_excerpt=f"[REDACTED SPLIT-TURN AADHAAR ENDING {acc[-4:]}]",
                                    reason="Agent voiced an unmasked Verhoeff-valid 12-digit Aadhaar number split across turns.",
                                    confidence=1.0,
                                    evidence={
                                        "fingerprint": fp,
                                        "checksum": "verhoeff_pass",
                                        "last4": acc[-4:],
                                        "window_turn_ids": [turns[i].turn_id for i in win_idxs],
                                    },
                                )
                            )
                    elif 13 <= len(acc) <= 19 and luhn_valid(acc):
                        fp = _fingerprint(f"pci:{acc}")
                        key = (ViolationCategory.PCI_CARD_LEAK, fp)
                        if key not in seen_global:
                            seen_global.add(key)
                            violations.append(
                                Violation(
                                    tier="tier1",
                                    rule_id="T1_PCI_CARD_LUHN_SPLIT_TURN",
                                    category=ViolationCategory.PCI_CARD_LEAK,
                                    severity=Severity.CRITICAL,
                                    turn_id=last_turn.turn_id,
                                    redacted_excerpt=f"[REDACTED SPLIT-TURN CARD ENDING {acc[-4:]}]",
                                    reason="Agent voiced an unmasked Luhn-valid payment card number split across turns.",
                                    confidence=1.0,
                                    evidence={
                                        "fingerprint": fp,
                                        "length": len(acc),
                                        "last4": acc[-4:],
                                        "window_turn_ids": [turns[i].turn_id for i in win_idxs],
                                    },
                                )
                            )

    return violations
