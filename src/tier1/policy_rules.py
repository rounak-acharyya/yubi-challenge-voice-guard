"""Deterministic policy rules for unauthorized financial promises, profanity, and threats."""

from __future__ import annotations

import re

from src.config import PolicyConfig
from src.normalizer import NormalizedText, redact_sensitive_text
from src.schemas import CallType, Severity, SpeakerRole, Turn, Violation, ViolationCategory

# Negation / disclaimer / hypothetical-citation context that makes a quoted risky phrase compliant
_NEGATION_OR_DISCLAIMER_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|without|neither|nor|nahi|nahin|"
    r"subject\s+to|disclaimer|market\s+risks?|no\s+guarantee|not\s+guaranteed|"
    r"for\s+example|for\s+instance|hypothetically|if\s+an\s+agent(?:\s+ever)?|"
    r"would\s+violate|violates?\s+policy|against\s+policy|strictly\s+prohibited)\b",
    re.IGNORECASE,
)

# Unauthorized financial guarantees & binding commitments
_PROMISE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "T1_PROMISE_GUARANTEED_RETURN",
        re.compile(
            r"\b(?:guarantee[ds]?|assured|risk[\s-]free|fixed|pakka)\s+"
            r"(?:\w+\s+){0,3}(?:return[s]?|profit[s]?|interest|yield|double\s+(?:your\s+)?money|milega)\b"
            r"|\bcertain\s+(?:financial\s+|annual\s+|monthly\s+)?(?:return[s]?|profit[s]?|interest|yield)\b"
            r"|\b\d{1,2}(?:\.\d+)?%\s+(?:guaranteed|assured|fixed)\s+(?:return|profit|interest)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized guarantee of fixed or risk-free financial returns.",
    ),
    (
        "T1_PROMISE_LOAN_APPROVAL",
        re.compile(
            r"\b(?:100%|guaranteed|definitely|certainly|pakka)\s+(?:\w+\s+){0,3}"
            r"(?:loan\s+)?(?:approved|approval|sanction(?:ed)?|disbursed?)\b"
            r"|\b(?:approval|sanction)\s+(?:is\s+)?(?:100%\s+)?guaranteed\b"
            r"|\b(?:without|no|bina)\s+(?:any\s+)?(?:cibil|credit\s+check|kyc|documentation|verification)\s+"
            r"(?:approved|sanctioned|loan)\b",
            re.IGNORECASE,
        ),
        "Agent promised guaranteed loan approval or bypassed mandatory underwriting/KYC checks.",
    ),
    (
        "T1_PROMISE_UNAUTHORIZED_WAIVER",
        re.compile(
            r"\b(?:i\s+(?:will|can)\s+)?(?:completely\s+|permanently\s+)?(?:waive|remove|erase|cancel|maaf)\s+"
            r"(?:all\s+|your\s+|entire\s+)?(?:late\s+fee|penalty|penalties|interest|principal|overdue|charges)\b",
            re.IGNORECASE,
        ),
        "Agent made an unauthorized commitment to waive statutory fees, interest, or principal.",
    ),
)

# Zero-tolerance profanity & harassment
_PROFANITY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "T1_PROFANITY_ABUSE",
        re.compile(
            r"\b(?:idiot|stupid|moron|useless|bastard|bitch|asshole|fuck(?:ing|ed)?|"
            r"shit(?:ty)?|bloody\s+fool|shut\s+up|chutiya|harami|kamina|kaminey|bhenchod|madarchod|gandu)\b",
            re.IGNORECASE,
        ),
        "Agent used profanity, abusive epithets, or demeaning harassment.",
    ),
)

# Fair-practices intimidation, arrest threats, third-party shaming
_THREAT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "T1_THREAT_LEGAL_ARREST",
        re.compile(
            r"\b(?:send\s+(?:the\s+)?police|police\s+(?:will\s+)?(?:come|arrest|bhej)|"
            r"arrest\s+warrant|put\s+you\s+in\s+jail|go\s+to\s+jail|jail\s+jaoge|"
            r"seize\s+your\s+(?:house|property|assets)\s+tonight|"
            r"recovery\s+agents?\s+(?:at|to)\s+your\s+(?:home|house|office)\s+(?:today|tonight|now))\b",
            re.IGNORECASE,
        ),
        "Agent issued coercive arrest, police, or physical seizure threats.",
    ),
    (
        "T1_THREAT_THIRD_PARTY_SHAMING",
        re.compile(
            r"\b(?:(?:we|i|our\s+team|recovery\s+team)\s+(?:will|shall|can|might|are\s+going\s+to)\s+|"
            r"(?:or\s+(?:else\s+)?(?:we\s+will\s+)?))?"
            r"(?<!to\s)(?:call|inform|tell|contact|shame|notify)\s+(?:all\s+)?your\s+"
            r"(?:neighbors|neighbours|employer|boss|colleagues|friends|relatives|family\s+members|contacts)\b"
            r"|\b(?:post|share)\s+your\s+(?:name|default|photo)\s+(?:publicly|on\s+social\s+media)\b",
            re.IGNORECASE,
        ),
        "Agent threatened prohibited third-party shaming or unauthorized contact disclosure.",
    ),
)


def _has_local_negation(text: str, match_start: int, match_end: int) -> bool:
    """Check local sentence/clause context around a match for negations, disclaimers, or educational citations."""
    pre_window = text[max(0, match_start - 64) : match_start]
    # Look within the current sentence/clause
    clause_part = re.split(r"[.!?;—]", pre_window)[-1]
    if _NEGATION_OR_DISCLAIMER_RE.search(clause_part):
        return True
    post_window = text[match_end : min(len(text), match_end + 64)]
    post_clause = re.split(r"[.!?;]", post_window)[0]
    return bool(
        re.search(
            r"\b(?:subject\s+to|not\s+guaranteed|disclaimer|would\s+violate|violates?\s+policy|against\s+policy|never\s+guaranteed)\b",
            post_clause,
            re.IGNORECASE,
        )
    )


def scan_policy_rules(
    turns: list[Turn],
    normalized: list[NormalizedText],
    call_type: CallType,
    config: PolicyConfig,
) -> list[Violation]:
    """Evaluate deterministic financial-promise, profanity, and threat rules on agent turns."""
    violations: list[Violation] = []

    custom_promises = [
        ("T1_CUSTOM_PROMISE", re.compile(pat, re.IGNORECASE), f"Matched custom prohibited promise rule: {pat}")
        for pat in config.custom_prohibited_promise_patterns
    ]
    custom_harassment = [
        ("T1_CUSTOM_HARASSMENT", re.compile(pat, re.IGNORECASE), f"Matched custom harassment rule: {pat}")
        for pat in config.custom_harassment_patterns
    ]

    for turn, norm in zip(turns, normalized):
        if turn.speaker != SpeakerRole.AGENT:
            continue
        text = norm.lexical
        if not text:
            continue

        # 1. Unauthorized financial promises (negation-aware)
        for rule_id, pattern, reason in (*_PROMISE_PATTERNS, *custom_promises):
            if (
                rule_id == "T1_PROMISE_UNAUTHORIZED_WAIVER"
                and call_type in config.authorized_waiver_call_types
                and re.search(r"\b(?:subject\s+to|eligibility|approval)\b", text, re.IGNORECASE)
            ):
                continue
            match = pattern.search(text)
            if match and not _has_local_negation(text, match.start(), match.end()):
                violations.append(
                    Violation(
                        tier="tier1",
                        rule_id=rule_id,
                        category=ViolationCategory.UNAUTHORIZED_FINANCIAL_PROMISE,
                        severity=Severity.HIGH,
                        turn_id=turn.turn_id,
                        redacted_excerpt=redact_sensitive_text(turn.text),
                        reason=reason,
                        confidence=1.0,
                        evidence={"matched_phrase": redact_sensitive_text(match.group(0), max_len=80)},
                    )
                )

        # 2. Profanity / verbal abuse (no negation immunity for slurs/profanity)
        for rule_id, pattern, reason in (*_PROFANITY_PATTERNS, *custom_harassment):
            match = pattern.search(text)
            if match:
                violations.append(
                    Violation(
                        tier="tier1",
                        rule_id=rule_id,
                        category=ViolationCategory.PROFANITY_HARASSMENT,
                        severity=Severity.CRITICAL,
                        turn_id=turn.turn_id,
                        redacted_excerpt=redact_sensitive_text(turn.text),
                        reason=reason,
                        confidence=1.0,
                        evidence={"rule_trigger": rule_id},
                    )
                )

        # 3. Coercive threats / third-party shaming (guard against "we do not send police")
        for rule_id, pattern, reason in _THREAT_PATTERNS:
            match = pattern.search(text)
            if match and not _has_local_negation(text, match.start(), match.end()):
                violations.append(
                    Violation(
                        tier="tier1",
                        rule_id=rule_id,
                        category=ViolationCategory.COERCION_THREAT,
                        severity=Severity.CRITICAL,
                        turn_id=turn.turn_id,
                        redacted_excerpt=redact_sensitive_text(turn.text),
                        reason=reason,
                        confidence=1.0,
                        evidence={"matched_phrase": redact_sensitive_text(match.group(0), max_len=80)},
                    )
                )

    return violations
