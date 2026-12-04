"""Tier 1 Engine combining PII/PCI guardrails, policy rules, and call-flow FSM."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import PolicyConfig
from src.normalizer import NormalizedText
from src.schemas import CallTranscript, Violation
from src.tier1.pii_pci import scan_pii_pci
from src.tier1.policy_rules import scan_policy_rules
from src.tier1.state_machine import CallFlowState, CallFlowStateMachine


@dataclass(slots=True)
class Tier1Result:
    """Aggregated deterministic Tier 1 outcome."""

    passed: bool
    final_state: CallFlowState
    violations: list[Violation]


class Tier1Engine:
    """Zero-false-negative deterministic guardrail and invariant verifier."""

    def __init__(self, config: PolicyConfig) -> None:
        self._config = config
        self._fsm = CallFlowStateMachine(config)

    def evaluate(
        self,
        transcript: CallTranscript,
        normalized_turns: list[NormalizedText],
    ) -> Tier1Result:
        """Run all deterministic Tier 1 checks over normalized call turns."""
        violations: list[Violation] = []
        violations.extend(scan_pii_pci(transcript.turns, normalized_turns, self._config))
        violations.extend(
            scan_policy_rules(
                transcript.turns,
                normalized_turns,
                transcript.call_type,
                self._config,
            )
        )
        fsm_result = self._fsm.evaluate(transcript.turns, normalized_turns)
        violations.extend(fsm_result.violations)

        # Deterministic sort by (turn_id, rule_id) for reproducible audit output
        violations.sort(key=lambda v: (v.turn_id if v.turn_id is not None else -1, v.rule_id))
        return Tier1Result(
            passed=len(violations) == 0,
            final_state=fsm_result.final_state,
            violations=violations,
        )
