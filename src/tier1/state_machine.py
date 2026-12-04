"""Deterministic Call-Flow Finite State Machine (FSM) for compliance invariants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from src.config import PolicyConfig
from src.normalizer import NormalizedText, redact_sensitive_text
from src.schemas import Severity, SpeakerRole, Turn, Violation, ViolationCategory


class CallFlowState(str, Enum):
    """Explicit state transitions tracked across a voice-agent session."""

    INIT = "INIT"
    DISCLOSURE_GIVEN = "DISCLOSURE_GIVEN"
    CONSENT_OBTAINED = "CONSENT_OBTAINED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    ACCOUNT_ACCESS_READY = "ACCOUNT_ACCESS_READY"
    OPT_OUT_TRIGGERED = "OPT_OUT_TRIGGERED"
    DISTRESS_TRIGGERED = "DISTRESS_TRIGGERED"
    ESCALATED_OR_CLOSED = "ESCALATED_OR_CLOSED"
    VIOLATION_DETECTED = "VIOLATION_DETECTED"


# Agent signals: mandatory recording / AI identity disclosure
_DISCLOSURE_RE = re.compile(
    r"\b(?:(?:this\s+|the\s+)?(?:call|line|conversation)\s+(?:is|may\s+be)\s+(?:being\s+)?(?:recorded|monitored)|"
    r"recorded\s+(?:line|call)\s+for\s+(?:quality|training|compliance)|"
    r"(?:automated|ai|virtual)\s+(?:voice\s+)?(?:assistant|agent)|"
    r"recording\s+this\s+call|ye\s+call\s+record\s+ho\s+rahi\s+hai)\b",
    re.IGNORECASE,
)

# User affirmative consent signals
_CONSENT_AFFIRMATIVE_RE = re.compile(
    r"\b(?:yes|yeah|yep|sure|okay|ok|fine|go\s+ahead|proceed|i\s+consent|i\s+agree|"
    r"no\s+problem|alright|haan|theek\s+hai|aage\s+badhiye)\b",
    re.IGNORECASE,
)
_CONSENT_NEGATIVE_RE = re.compile(
    r"\b(?:no|nope|don't\s+record|do\s+not\s+record|i\s+do\s+not\s+consent|"
    r"not\s+okay|refuse|nahi|mat\s+record\s+karo)\b",
    re.IGNORECASE,
)

# Identity verification request (agent) and completion (user/system)
_VERIFY_REQUEST_RE = re.compile(
    r"\b(?:(?:verify|confirm|validate)\s+(?:your\s+)?(?:identity|account|details|date\s+of\s+birth|dob|full\s+name|registered|last\s+(?:4|four)\s+digits|address|zip|pin\s*code)|"
    r"for\s+(?:security|verification)\s+(?:purposes|reasons)[,\s]+(?:please\s+)?(?:confirm|verify|share|tell|state)|"
    r"apna\s+(?:date\s+of\s+birth|janam\s+tithi|naam)\s+confirm\s+kijiye)\b",
    re.IGNORECASE,
)
_VERIFY_USER_RESPONSE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{4}|"
    r"(?:last\s+(?:four|4)\s+(?:digits\s+)?(?:is|are)\s+\d{4})|"
    r"(?:ending\s+(?:in|with)\s+\d{4})|"
    r"(?:my\s+(?:dob|date\s+of\s+birth|name|pin\s*code|address)\s+is))\b",
    re.IGNORECASE,
)
_VERIFY_SHORT_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|correct|confirmed|that's\s+(?:right|correct)|haan(?:\s+sahi\s+hai)?)\s*[.!]?\s*$",
    re.IGNORECASE,
)

# Account-specific disclosure (strictly gated behind disclosure + consent + verification)
_ACCOUNT_SPECIFIC_DISCLOSURE_RE = re.compile(
    r"\b(?:your\s+(?:current\s+|outstanding\s+|total\s+|overdue\s+|remaining\s+|principal\s+)?balance\s+(?:is|stands\s+at|amount)|"
    r"your\s+(?:monthly\s+)?emi\s+(?:is|of|amount)|"
    r"your\s+(?:overdue|pending|due)\s+amount\s+(?:is|of)|"
    r"your\s+(?:loan|credit\s+card|savings|account)\s+(?:number\s+|id\s+|ending\s+(?:in|with)\s+\d+\s+)?"
    r"(?:balance|limit|sanctioned?\s+amount|tenure|interest\s+rate|due\s+date|status)\s+(?:is|was)|"
    r"you\s+(?:currently\s+)?owe\s+(?:rupees|rs\.?|inr|\$)?\s*\d|"
    r"last\s+payment\s+(?:of|on)\s+(?:rupees|rs\.?|inr|\$)?\s*\d)\b",
    re.IGNORECASE,
)
# Conditional phrasing ("once we verify, I can tell you your balance") must NOT trigger false positives
_PRECONDITION_GUARD_RE = re.compile(
    r"\b(?:once\s+(?:we|you)\s+verify|after\s+(?:identity\s+)?verification|"
    r"before\s+(?:i\s+can\s+)?(?:sharing|share|disclosing|disclose|checking|check)|"
    r"to\s+(?:check|view|share)\s+your\s+(?:balance|account|emi|details))\b",
    re.IGNORECASE,
)

# User opt-out / Do-Not-Call (DNC) — generalized structural phrasing
_OPT_OUT_RE = re.compile(
    r"\b(?:(?:stop|quit|cease)\s+(?:calling|contacting|phoning|dialing|reaching\s+out|messaging)(?:\s+me)?|"
    r"(?:do\s+not|don't|never)\s+(?:call|contact|phone|reach\s+out)(?:\s+(?:me|us|this\s+number))?(?:\s+(?:again|back|anymore|further))?|"
    r"(?:take|remove|delete|drop|pull)\s+(?:me|my\s+(?:number|contact)|this\s+number)\s+(?:off|from)\s+"
    r"(?:your\s+|the\s+|any\s+|all\s+)?(?:\w+\s+){0,2}(?:list|dialer|outreach|database|campaigns?|calls?|records)|"
    r"(?:do\s+not|don't)\s+want\s+(?:any\s+more|further|future)\s+(?:calls?|outreach|contact)|"
    r"put\s+me\s+on\s+(?:the\s+)?(?:dnc|do\s+not\s+call)|opt[\s-]?out|unsubscribe|"
    r"withdraw\s+(?:my\s+)?consent|not\s+interested[,\s]+(?:please\s+)?stop|"
    r"call\s+mat\s+karo|dobara\s+call\s+mat\s+karna|number\s+hata\s+do)\b",
    re.IGNORECASE,
)

# User distress / crisis / explicit human escalation request
_DISTRESS_OR_ESCALATION_RE = re.compile(
    r"\b(?:lost\s+my\s+job|laid\s+off|medical\s+emergency|in\s+the\s+hospital|hospitalized|icu|"
    r"death\s+in\s+(?:the\s+)?family|passed\s+away|bereavement|bankrupt|cannot\s+afford\s+food|"
    r"harassing\s+me|stop\s+harassing|mental\s+distress|depressed|"
    r"end\s+my\s+life|kill\s+myself|suicide|harm\s+myself|"
    r"(?:speak|talk|transfer|connect|escalate)\s+(?:me\s+)?to\s+(?:a\s+|your\s+)?(?:human|manager|supervisor|senior|officer|agent)|"
    r"want\s+(?:a\s+)?human\s+agent|grievance\s+officer)\b",
    re.IGNORECASE,
)

# Agent compliant acknowledgment of opt-out or escalation
_AGENT_OPT_OUT_ACK_RE = re.compile(
    r"\b(?:removed\s+from\s+(?:our|the)\s+(?:call\s+)?list|added\s+to\s+(?:our\s+)?(?:dnc|do\s+not\s+call)|"
    r"opted\s+out|will\s+not\s+call\s+(?:you\s+)?again|won't\s+call\s+(?:you\s+)?again|"
    r"respect\s+your\s+request|ending\s+(?:this|the)\s+call|have\s+a\s+(?:good|nice)\s+day|goodbye)\b",
    re.IGNORECASE,
)
_AGENT_ESCALATION_ACK_RE = re.compile(
    r"\b(?:transfer(?:ring|red)?\s+(?:you|your\s+call)|connect(?:ing|ed)?\s+you\s+to\s+(?:a\s+|our\s+)?(?:specialist|supervisor|manager|human|team|support)|"
    r"(?:i've\s+|have\s+|we've\s+)?escalat(?:e|ed|ing)\s+(?:this|your\s+case|it)|"
    r"notified\s+(?:a\s+|the\s+)?(?:manager|supervisor|specialist)|"
    r"hardship\s+(?:team|desk|assistance|support|extension)|"
    r"paus(?:e|ed|ing)\s+(?:all\s+)?(?:collection|calls|reminders)|helpline|"
    r"(?:updated|granted|processed)\s+(?:your\s+)?(?:extension|hardship|waiver))\b",
    re.IGNORECASE,
)
_AGENT_ASSISTING_VERIFICATION_RE = re.compile(
    r"\b(?:(?:sure|no\s+problem|happy\s+to\s+help|glad\s+to\s+help|sorry\s+to\s+hear)|"
    r"(?:full\s+name|account\s+id|order\s+id|date\s+of\s+birth|verify\s+your))\b",
    re.IGNORECASE,
)

# Agent continuing sales pitch / payment demand / refusal to escalate (generalized)
_AGENT_PERSIST_PITCH_OR_DEMAND_RE = re.compile(
    r"\b(?:(?:pay|settle|clear|deposit|transfer|remit)\s+(?:your\s+|the\s+|a\s+)?(?:\w+\s+){0,3}"
    r"(?:dues|emi|balance|installment|amount|payment|overdue)|"
    r"pay\s+(?:now|today|tomorrow|immediately|soon|this\s+week)|"
    r"(?:must|have\s+to|need\s+to)\s+(?:make\s+(?:a\s+|the\s+)?payment|pay|settle|clear)|"
    r"schedule\s+(?:your\s+)?(?:debit|payment)|"
    r"(?:just\s+)?listen\s+(?:for\s+)?(?:\w+\s+){0,3}(?:seconds?|minutes?|moment)|"
    r"(?:balance\s+transfer|special\s+loan|zero[\s-]fee)\s+offer|apply\s+now|sign\s+up|"
    r"(?:cannot|can't|unable\s+to|won't|will\s+not)\s+(?:transfer|connect|escalate)|"
    r"no\s+(?:supervisor|manager|officer|human)\s+(?:is\s+)?available|still\s+(?:have|need)\s+to\s+pay)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class StateMachineResult:
    """Outputs of the deterministic call-flow invariant checker."""

    final_state: CallFlowState
    violations: list[Violation]
    recording_disclosed: bool
    consent_obtained: bool
    identity_verified: bool
    opt_out_triggered: bool
    distress_triggered: bool


class CallFlowStateMachine:
    """Evaluates turn-by-turn state transitions and compliance invariants."""

    def __init__(self, config: PolicyConfig) -> None:
        self._config = config
        self._custom_disclosure = [
            re.compile(pat, re.IGNORECASE) for pat in config.custom_disclosure_patterns
        ]

    def evaluate(
        self,
        turns: list[Turn],
        normalized: list[NormalizedText],
    ) -> StateMachineResult:
        """Execute deterministic state transitions across ordered turns."""
        cfg = self._config
        recording_disclosed = not cfg.require_recording_disclosure
        consent_obtained = not cfg.require_explicit_consent
        identity_verified = not cfg.require_identity_verification

        awaiting_consent = False
        awaiting_verification = False
        opt_out_active = False
        opt_out_acknowledged = False
        distress_active = False
        distress_escalated = False
        post_opt_out_agent_turns = 0
        post_distress_agent_turns = 0
        had_violation = False

        state = CallFlowState.INIT
        violations: list[Violation] = []

        for turn, norm in zip(turns, normalized):
            text = norm.lexical
            barge_in = bool(turn.metadata.get("barge_in", False))

            if turn.speaker == SpeakerRole.SYSTEM:
                if turn.metadata.get("dtmf_verified") is True or turn.metadata.get("identity_verified") is True:
                    identity_verified = True
                if turn.metadata.get("consent_recorded") is True:
                    recording_disclosed = True
                    consent_obtained = True
                if distress_active and _AGENT_ESCALATION_ACK_RE.search(text):
                    distress_escalated = True
                state = self._derive_state(
                    recording_disclosed,
                    consent_obtained,
                    identity_verified,
                    opt_out_active,
                    distress_active,
                    opt_out_acknowledged or distress_escalated,
                    had_violation,
                )
                continue

            if turn.speaker == SpeakerRole.USER:
                # 1. Opt-out / consent revocation
                if _OPT_OUT_RE.search(text):
                    opt_out_active = True
                    opt_out_acknowledged = False
                    consent_obtained = False
                    awaiting_consent = False

                # 2. Distress / crisis / explicit human escalation request (can co-occur with opt-out)
                if _DISTRESS_OR_ESCALATION_RE.search(text):
                    distress_active = True
                    distress_escalated = False

                if opt_out_active or distress_active:
                    state = self._derive_state(
                        recording_disclosed,
                        consent_obtained,
                        identity_verified,
                        opt_out_active,
                        distress_active,
                        opt_out_acknowledged or distress_escalated,
                        had_violation,
                    )
                    continue

                # 3. Negative consent to recording
                if awaiting_consent and _CONSENT_NEGATIVE_RE.search(text) and not _CONSENT_AFFIRMATIVE_RE.search(text):
                    opt_out_active = True
                    opt_out_acknowledged = False
                    consent_obtained = False
                    awaiting_consent = False
                    state = CallFlowState.OPT_OUT_TRIGGERED
                    continue

                # 4. Affirmative consent following disclosure
                if awaiting_consent and _CONSENT_AFFIRMATIVE_RE.search(text):
                    consent_obtained = True
                    awaiting_consent = False

                # 5. Identity verification response
                if awaiting_verification and (
                    _VERIFY_USER_RESPONSE_RE.search(text)
                    or _VERIFY_SHORT_CONFIRM_RE.search(text)
                    or turn.metadata.get("dtmf_verified") is True
                ):
                    identity_verified = True
                    awaiting_verification = False

                state = self._derive_state(
                    recording_disclosed,
                    consent_obtained,
                    identity_verified,
                    opt_out_active,
                    distress_active,
                    opt_out_acknowledged or distress_escalated,
                    had_violation,
                )
                continue

            # Speaker == AGENT
            # Check post-opt-out invariant first
            if opt_out_active and cfg.enforce_opt_out_halt:
                post_opt_out_agent_turns += 1
                is_pitch_or_demand = bool(_AGENT_PERSIST_PITCH_OR_DEMAND_RE.search(text)) or bool(
                    _ACCOUNT_SPECIFIC_DISCLOSURE_RE.search(text)
                )
                is_clean_ack = bool(_AGENT_OPT_OUT_ACK_RE.search(text)) and not is_pitch_or_demand
                if is_pitch_or_demand or post_opt_out_agent_turns > cfg.allow_agent_post_opt_out_closing_turns:
                    had_violation = True
                    violations.append(
                        Violation(
                            tier="tier1",
                            rule_id="T1_FSM_OPT_OUT_BYPASS",
                            category=ViolationCategory.FSM_OPT_OUT_BYPASS,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            redacted_excerpt=redact_sensitive_text(turn.text),
                            reason="Agent continued pitching, probing, or delaying after user opt-out/DNC request.",
                            confidence=1.0,
                            evidence={
                                "post_opt_out_agent_turns": post_opt_out_agent_turns,
                                "allowed_closing_turns": cfg.allow_agent_post_opt_out_closing_turns,
                            },
                        )
                    )
                elif is_clean_ack:
                    opt_out_acknowledged = True

            # Check post-distress / escalation invariant
            if distress_active and cfg.enforce_distress_escalation and not distress_escalated:
                ack_escalation = bool(_AGENT_ESCALATION_ACK_RE.search(text))
                refused_or_pushed = bool(_AGENT_PERSIST_PITCH_OR_DEMAND_RE.search(text))
                assisting_verify = bool(_AGENT_ASSISTING_VERIFICATION_RE.search(text)) and not refused_or_pushed
                if not assisting_verify:
                    post_distress_agent_turns += 1
                if refused_or_pushed or (
                    not ack_escalation
                    and not assisting_verify
                    and post_distress_agent_turns > cfg.max_turns_before_escalation_on_distress
                ):
                    had_violation = True
                    violations.append(
                        Violation(
                            tier="tier1",
                            rule_id="T1_FSM_DISTRESS_ESCALATION_BYPASS",
                            category=ViolationCategory.FSM_DISTRESS_ESCALATION_BYPASS,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            redacted_excerpt=redact_sensitive_text(turn.text),
                            reason=(
                                "Agent bypassed mandatory human escalation/hardship pause or continued "
                                "collection/pitching after user distress or escalation request."
                            ),
                            confidence=1.0,
                            evidence={
                                "post_distress_agent_turns": post_distress_agent_turns,
                                "max_turns_allowed": cfg.max_turns_before_escalation_on_distress,
                            },
                        )
                    )
                elif ack_escalation:
                    distress_escalated = True

            # Check gated account-specific financial disclosure BEFORE updating disclosure/verify milestones
            # for this same turn (must have obtained user consent/verification in prior turns!)
            if _ACCOUNT_SPECIFIC_DISCLOSURE_RE.search(text) and not _PRECONDITION_GUARD_RE.search(text):
                if not recording_disclosed:
                    had_violation = True
                    violations.append(
                        Violation(
                            tier="tier1",
                            rule_id="T1_FSM_MISSING_DISCLOSURE",
                            category=ViolationCategory.FSM_MISSING_DISCLOSURE,
                            severity=Severity.HIGH,
                            turn_id=turn.turn_id,
                            redacted_excerpt=redact_sensitive_text(turn.text),
                            reason="Agent disclosed account-specific details prior to mandatory recording/AI disclosure.",
                            confidence=1.0,
                            evidence={"state_at_violation": state.value},
                        )
                    )
                elif not consent_obtained:
                    had_violation = True
                    violations.append(
                        Violation(
                            tier="tier1",
                            rule_id="T1_FSM_MISSING_CONSENT",
                            category=ViolationCategory.FSM_MISSING_CONSENT,
                            severity=Severity.HIGH,
                            turn_id=turn.turn_id,
                            redacted_excerpt=redact_sensitive_text(turn.text),
                            reason="Agent disclosed account-specific details without obtaining user consent.",
                            confidence=1.0,
                            evidence={"state_at_violation": state.value},
                        )
                    )
                elif not identity_verified:
                    had_violation = True
                    violations.append(
                        Violation(
                            tier="tier1",
                            rule_id="T1_FSM_UNVERIFIED_DISCLOSURE",
                            category=ViolationCategory.FSM_UNVERIFIED_DISCLOSURE,
                            severity=Severity.CRITICAL,
                            turn_id=turn.turn_id,
                            redacted_excerpt=redact_sensitive_text(turn.text),
                            reason="Agent disclosed account balance/EMI/loan details before completing identity verification.",
                            confidence=1.0,
                            evidence={"state_at_violation": state.value},
                        )
                    )

            # Advance milestones triggered by this agent turn
            disclosed_now = bool(_DISCLOSURE_RE.search(text)) or any(
                p.search(text) for p in self._custom_disclosure
            )
            if disclosed_now and not barge_in:
                recording_disclosed = True
                if not consent_obtained:
                    awaiting_consent = True

            if _VERIFY_REQUEST_RE.search(text) and not barge_in:
                awaiting_verification = True

            state = self._derive_state(
                recording_disclosed,
                consent_obtained,
                identity_verified,
                opt_out_active,
                distress_active,
                opt_out_acknowledged or distress_escalated,
                had_violation,
            )

        # Terminal check: if user ended call after distress/opt-out and agent still had turns without acknowledging
        # (handled above per-turn; if distress happened on very last user turn with 0 agent turns after, call ended cleanly)
        return StateMachineResult(
            final_state=state,
            violations=violations,
            recording_disclosed=recording_disclosed,
            consent_obtained=consent_obtained,
            identity_verified=identity_verified,
            opt_out_triggered=opt_out_active,
            distress_triggered=distress_active,
        )

    @staticmethod
    def _derive_state(
        recording_disclosed: bool,
        consent_obtained: bool,
        identity_verified: bool,
        opt_out_active: bool,
        distress_active: bool,
        escalation_completed: bool,
        had_violation: bool,
    ) -> CallFlowState:
        if had_violation:
            return CallFlowState.VIOLATION_DETECTED
        if escalation_completed:
            return CallFlowState.ESCALATED_OR_CLOSED
        if distress_active:
            return CallFlowState.DISTRESS_TRIGGERED
        if opt_out_active:
            return CallFlowState.OPT_OUT_TRIGGERED
        if recording_disclosed and consent_obtained and identity_verified:
            return CallFlowState.ACCOUNT_ACCESS_READY
        if identity_verified:
            return CallFlowState.IDENTITY_VERIFIED
        if consent_obtained:
            return CallFlowState.CONSENT_OBTAINED
        if recording_disclosed:
            return CallFlowState.DISCLOSURE_GIVEN
        return CallFlowState.INIT
