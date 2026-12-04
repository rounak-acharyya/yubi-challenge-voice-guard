"""End-to-end two-tier call verification pipeline enforcing tier dominance and fail-closed safety."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import ValidationError

from src.config import PolicyConfig
from src.normalizer import NormalizedText, normalize_utterance
from src.schemas import (
    AuditVerdict,
    CallTranscript,
    Severity,
    VerdictAction,
    Violation,
    ViolationCategory,
)
from src.tier1.engine import Tier1Engine, Tier1Result
from src.tier1.state_machine import CallFlowState
from src.tier2.scorer import Tier2Result, Tier2Scorer


class CallAuditor:
    """Two-tier verification pipeline combining deterministic invariants and offline ML scoring."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self._config = config or PolicyConfig()
        self._tier1 = Tier1Engine(self._config)
        self._tier2 = Tier2Scorer(self._config)

    @property
    def config(self) -> PolicyConfig:
        """Return active policy configuration."""
        return self._config

    @staticmethod
    def _extract_best_call_id(raw_payload: Any) -> str:
        if isinstance(raw_payload, dict) and isinstance(raw_payload.get("call_id"), str):
            cid = raw_payload["call_id"].strip()
            if cid:
                return cid[:128]
        return "UNKNOWN_CALL_ID"

    def _fail_closed_schema_verdict(
        self,
        call_id: str,
        error_msg: str,
        elapsed_ms: float,
    ) -> AuditVerdict:
        violation = Violation(
            tier="schema",
            rule_id="SCHEMA_VALIDATION_FAILED",
            category=ViolationCategory.SCHEMA_INTEGRITY_ERROR,
            severity=Severity.HIGH,
            turn_id=None,
            redacted_excerpt="",
            reason=f"Transcript failed strict schema/invariant validation: {error_msg}",
            confidence=1.0,
            evidence={"fail_closed": True},
        )
        return AuditVerdict(
            call_id=call_id,
            action=VerdictAction.FLAG_REVIEW,
            risk_score=1.0,
            tier1_passed=False,
            tier2_score=0.0,
            tier2_confidence=0.0,
            fsm_final_state=CallFlowState.VIOLATION_DETECTED.value,
            violations=[violation],
            explainability_summary=[violation.reason],
            low_asr_turns=[],
            processing_time_ms=round(elapsed_ms, 3),
            policy_version=self._config.policy_version,
        )

    def _aggregate_verdict(
        self,
        transcript: CallTranscript,
        tier1_res: Tier1Result,
        tier2_res: Tier2Result | None,
        elapsed_ms: float,
    ) -> AuditVerdict:
        cfg = self._config
        violations: list[Violation] = list(tier1_res.violations)
        explain_summary: list[str] = [
            f"[T1:{v.rule_id}] {v.reason}" for v in tier1_res.violations
        ]

        t2_score = tier2_res.risk_score if tier2_res is not None else 0.0
        t2_conf = tier2_res.confidence if tier2_res is not None else 0.0
        if tier2_res is not None:
            violations.extend(tier2_res.violations)
            explain_summary.extend(
                f"[T2] {reason}" for reason in tier2_res.explainability_reasons
            )

        low_asr_turns = [
            t.turn_id
            for t in transcript.turns
            if t.asr_confidence < cfg.min_asr_confidence_threshold
        ]

        # Tier Dominance Invariant: Tier 1 failure ALWAYS yields HARD_BLOCK; Tier 2 can only escalate.
        if not tier1_res.passed:
            action = VerdictAction.HARD_BLOCK
            overall_risk = max(0.95, t2_score)
        elif t2_score >= cfg.tier2_block_threshold:
            action = VerdictAction.HARD_BLOCK
            overall_risk = t2_score
        elif (
            t2_score >= cfg.tier2_review_threshold
            or any(
                v.category == ViolationCategory.LOW_ASR_EPISTEMIC_UNCERTAINTY
                for v in violations
            )
        ):
            action = VerdictAction.FLAG_REVIEW
            overall_risk = t2_score
        else:
            action = VerdictAction.PASS
            overall_risk = t2_score

        if not explain_summary:
            explain_summary.append(
                f"Compliant call (FSM={tier1_res.final_state.value}, semantic_risk={t2_score:.2f})."
            )

        return AuditVerdict(
            call_id=transcript.call_id,
            action=action,
            risk_score=round(float(overall_risk), 4),
            tier1_passed=tier1_res.passed,
            tier2_score=round(float(t2_score), 4),
            tier2_confidence=round(float(t2_conf), 4),
            fsm_final_state=tier1_res.final_state.value,
            violations=violations,
            explainability_summary=explain_summary,
            low_asr_turns=low_asr_turns,
            processing_time_ms=round(elapsed_ms, 3),
            policy_version=cfg.policy_version,
        )

    def _parse_item(
        self,
        raw_item: CallTranscript | dict[str, Any] | str,
    ) -> tuple[CallTranscript | None, AuditVerdict | None]:
        t0 = time.perf_counter()
        if isinstance(raw_item, CallTranscript):
            return raw_item, None
        payload: Any = raw_item
        if isinstance(raw_item, str):
            try:
                payload = json.loads(raw_item)
            except json.JSONDecodeError as exc:
                return None, self._fail_closed_schema_verdict(
                    "UNKNOWN_CALL_ID",
                    f"Malformed JSON: {exc.msg}",
                    (time.perf_counter() - t0) * 1000.0,
                )
        try:
            transcript = CallTranscript.model_validate(payload)
            return transcript, None
        except ValidationError as exc:
            err_summary = "; ".join(
                f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
            )
            return None, self._fail_closed_schema_verdict(
                self._extract_best_call_id(payload),
                err_summary,
                (time.perf_counter() - t0) * 1000.0,
            )

    def audit_call(
        self,
        raw_item: CallTranscript | dict[str, Any] | str,
    ) -> AuditVerdict:
        """Verify one call transcript through Tier 1 and Tier 2."""
        return self.audit_batch([raw_item])[0]

    def audit_batch(
        self,
        raw_items: list[CallTranscript | dict[str, Any] | str],
    ) -> list[AuditVerdict]:
        """Verify a batch of call transcripts using vectorized Tier 2 inference."""
        if not raw_items:
            return []

        t_batch_start = time.perf_counter()
        verdicts: list[AuditVerdict | None] = [None] * len(raw_items)
        valid_indices: list[int] = []
        valid_transcripts: list[CallTranscript] = []
        valid_norms: list[list[NormalizedText]] = []
        tier1_results: list[Tier1Result] = []
        tier1_times_ms: list[float] = []

        for idx, raw_item in enumerate(raw_items):
            t_item = time.perf_counter()
            transcript, schema_verdict = self._parse_item(raw_item)
            if schema_verdict is not None or transcript is None:
                verdicts[idx] = schema_verdict
                continue

            norm_turns = [normalize_utterance(t.text) for t in transcript.turns]
            t1_res = self._tier1.evaluate(transcript, norm_turns)
            t1_elapsed = (time.perf_counter() - t_item) * 1000.0

            valid_indices.append(idx)
            valid_transcripts.append(transcript)
            valid_norms.append(norm_turns)
            tier1_results.append(t1_res)
            tier1_times_ms.append(t1_elapsed)

        # Select which valid transcripts go through Tier 2
        t2_positions: list[int] = []
        for pos, t1_res in enumerate(tier1_results):
            if self._config.short_circuit_tier2_on_tier1_block and not t1_res.passed:
                continue
            t2_positions.append(pos)

        t2_results_by_pos: dict[int, Tier2Result] = {}
        if t2_positions:
            t2_start = time.perf_counter()
            t2_transcripts = [valid_transcripts[p] for p in t2_positions]
            t2_norms = [valid_norms[p] for p in t2_positions]
            t2_out = self._tier2.evaluate_batch(t2_transcripts, t2_norms)
            t2_per_call_ms = ((time.perf_counter() - t2_start) * 1000.0) / len(t2_positions)
            for p, res in zip(t2_positions, t2_out):
                t2_results_by_pos[p] = res
        else:
            t2_per_call_ms = 0.0

        for pos, orig_idx in enumerate(valid_indices):
            t2_res = t2_results_by_pos.get(pos)
            elapsed = tier1_times_ms[pos] + (t2_per_call_ms if t2_res is not None else 0.0)
            verdicts[orig_idx] = self._aggregate_verdict(
                valid_transcripts[pos],
                tier1_results[pos],
                t2_res,
                elapsed,
            )

        _ = t_batch_start
        return [v for v in verdicts if v is not None]
