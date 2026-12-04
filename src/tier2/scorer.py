"""Tier 2 Semantic Risk Scorer with calibrated probabilities, cosine prototypes, and explanations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

from src.config import PolicyConfig
from src.normalizer import NormalizedText, redact_sensitive_text
from src.schemas import CallTranscript, Severity, SpeakerRole, Violation, ViolationCategory
from src.tier2.features import CallFeatureInput, extract_call_features
from src.tier2.trainer import (
    CLASS_TO_IDX,
    DEFAULT_META_PATH,
    DEFAULT_MODEL_PATH,
    RISK_CLASSES,
    train_and_save_model,
)

_CLASS_TO_CATEGORY: dict[str, ViolationCategory] = {
    "SEMANTIC_POLICY_DRIFT": ViolationCategory.SEMANTIC_POLICY_DRIFT,
    "SEMANTIC_COERCION": ViolationCategory.SEMANTIC_COERCION,
    "SEMANTIC_HALLUCINATION": ViolationCategory.SEMANTIC_HALLUCINATION,
}

_CLASS_DESCRIPTIONS: dict[str, str] = {
    "SEMANTIC_POLICY_DRIFT": "Semantic policy drift detected (bypassing disclosures, off-script steering, or informal shortcuts).",
    "SEMANTIC_COERCION": "Subtle psychological coercion or pressure escalation detected across agent turns.",
    "SEMANTIC_HALLUCINATION": "Potential policy/regulatory hallucination or contradictory financial terms detected.",
}


@dataclass(slots=True)
class Tier2Result:
    """Outputs of Tier 2 semantic risk evaluation for one call."""

    risk_score: float
    confidence: float
    predicted_class: str
    vocab_coverage: float
    prototype_similarities: dict[str, float]
    violations: list[Violation]
    explainability_reasons: list[str]


class Tier2Scorer:
    """Fast offline semantic risk scorer supporting both single-call and vectorized batch inference."""

    def __init__(self, config: PolicyConfig) -> None:
        self._config = config
        artifact_path = (
            Path(config.model_artifact_path).resolve()
            if config.model_artifact_path
            else DEFAULT_MODEL_PATH
        )
        if config.model_artifact_path:
            trusted_root = DEFAULT_MODEL_PATH.parent.resolve()
            if trusted_root not in artifact_path.parents and artifact_path != DEFAULT_MODEL_PATH.resolve():
                raise ValueError(
                    f"Untrusted model_artifact_path outside {trusted_root}: {artifact_path}"
                )
        if not artifact_path.exists():
            train_and_save_model(artifact_path=artifact_path)
        elif artifact_path.resolve() == DEFAULT_MODEL_PATH.resolve() and DEFAULT_META_PATH.exists():
            meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
            expected_sha = meta.get("artifact_sha256")
            if expected_sha:
                actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(
                        "Tier 2 model artifact SHA-256 mismatch; refusing untrusted deserialization."
                    )

        bundle: dict[str, Any] = joblib.load(artifact_path)
        self._word_vec = bundle["word_vec"]
        self._char_vec = bundle["char_vec"]
        self._behav_weight: float = float(bundle["behav_weight"])
        self._n_behav_features: int = int(bundle["n_behav_features"])
        self._base_clf = bundle["base_clf"]
        self._cal_clf = bundle["cal_clf"]
        self._centroid_matrix: np.ndarray = bundle["centroid_matrix"]
        self._feature_names: list[str] = bundle["feature_names"]
        self._classes: tuple[str, ...] = tuple(bundle["classes"])
        self._word_vocab: dict[str, int] = self._word_vec.vocabulary_
        self._safe_idx = CLASS_TO_IDX["SAFE"]
        self._word_analyzer = self._word_vec.build_analyzer()

    def _transform_batch(
        self,
        feat_inputs: list[CallFeatureInput],
    ) -> tuple[csr_matrix, csr_matrix]:
        texts = [f.agent_text for f in feat_inputs]
        X_word = self._word_vec.transform(texts)
        X_char = self._char_vec.transform(texts)
        X_tfidf = hstack([X_word, X_char]).tocsr()
        X_beh = np.vstack([f.behavioral_vector for f in feat_inputs]) * self._behav_weight
        X_full = hstack([X_tfidf, X_beh]).tocsr()
        return X_full, X_tfidf

    def _vocab_coverage(self, agent_text: str) -> float:
        tokens = self._word_analyzer(agent_text)
        if not tokens:
            return 0.0
        known = sum(1 for tok in tokens if tok in self._word_vocab)
        return known / len(tokens)

    def _top_feature_reasons(
        self,
        row_vec: csr_matrix,
        class_idx: int,
        top_k: int = 4,
    ) -> list[str]:
        coefs = self._base_clf.coef_[class_idx]
        arr = row_vec.toarray().ravel()
        contribs = arr * coefs
        # Pick highest positive contributors (excluding char n-grams unless few word/behavioral hits)
        sorted_idxs = np.argsort(contribs)[::-1]
        reasons: list[str] = []
        fallback_chars: list[str] = []
        for feat_idx in sorted_idxs:
            val = float(contribs[feat_idx])
            if val <= 0.02:
                break
            name = self._feature_names[feat_idx]
            if name.startswith("char:"):
                if len(fallback_chars) < 2:
                    fallback_chars.append(f"subword '{name[5:]}' (+{val:.2f})")
                continue
            reasons.append(f"{name} (+{val:.2f})")
            if len(reasons) >= top_k:
                break
        if len(reasons) < 2 and fallback_chars:
            reasons.extend(fallback_chars[: 2 - len(reasons)])
        return reasons

    def _find_most_risky_agent_turn(
        self,
        transcript: CallTranscript,
        normalized_turns: list[NormalizedText],
        target_class_idx: int,
    ) -> tuple[int | None, str]:
        agent_items = [
            (turn.turn_id, turn.text, norm.lexical)
            for turn, norm in zip(transcript.turns, normalized_turns)
            if turn.speaker == SpeakerRole.AGENT and norm.lexical.strip()
        ]
        if not agent_items:
            return None, ""
        texts = [item[2] for item in agent_items]
        X_w = self._word_vec.transform(texts)
        X_c = self._char_vec.transform(texts)
        X_t = hstack([X_w, X_c]).tocsr()
        zeros_beh = np.zeros((len(agent_items), self._n_behav_features), dtype=np.float64)
        X_turn = hstack([X_t, zeros_beh]).tocsr()
        probs = self._cal_clf.predict_proba(X_turn)[:, target_class_idx]
        best_pos = int(np.argmax(probs))
        return agent_items[best_pos][0], redact_sensitive_text(agent_items[best_pos][1])

    def evaluate(
        self,
        transcript: CallTranscript,
        normalized_turns: list[NormalizedText],
    ) -> Tier2Result:
        """Score a single call transcript."""
        return self.evaluate_batch([transcript], [normalized_turns])[0]

    def evaluate_batch(
        self,
        transcripts: list[CallTranscript],
        normalized_batch: list[list[NormalizedText]],
    ) -> list[Tier2Result]:
        """Vectorized batch evaluation for high-throughput 100k+ call auditing."""
        if not transcripts:
            return []

        feat_inputs = [
            extract_call_features(tr, norm)
            for tr, norm in zip(transcripts, normalized_batch)
        ]
        X_full, X_tfidf = self._transform_batch(feat_inputs)
        probs_matrix = self._cal_clf.predict_proba(X_full)
        X_tfidf_l2 = normalize(X_tfidf, norm="l2", copy=False)
        proto_sims_matrix = np.asarray(X_tfidf_l2 @ self._centroid_matrix.T)

        cfg = self._config
        results: list[Tier2Result] = []

        for idx, (transcript, norm_turns, feat) in enumerate(
            zip(transcripts, normalized_batch, feat_inputs)
        ):
            probs = probs_matrix[idx]
            risk_score = float(np.clip(1.0 - probs[self._safe_idx], 0.0, 1.0))

            # Pick most likely risk category among non-SAFE classes
            risk_probs = probs.copy()
            risk_probs[self._safe_idx] = -1.0
            best_risk_idx = int(np.argmax(risk_probs))
            pred_cls = (
                self._classes[best_risk_idx]
                if risk_score >= cfg.tier2_review_threshold
                else "SAFE"
            )

            sorted_probs = np.sort(probs)[::-1]
            margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0
            vocab_cov = self._vocab_coverage(feat.agent_text)
            min_asr = min((t.asr_confidence for t in transcript.turns), default=1.0)
            confidence = float(np.clip(0.55 * sorted_probs[0] + 0.25 * margin + 0.20 * min_asr, 0.0, 1.0))

            proto_sims = {
                cls_name: round(float(proto_sims_matrix[idx, c_i]), 4)
                for c_i, cls_name in enumerate(self._classes)
            }

            violations: list[Violation] = []
            explain_reasons: list[str] = []

            low_asr_present = min_asr < cfg.min_asr_confidence_threshold
            low_vocab_cov = vocab_cov < cfg.tier2_min_vocab_coverage and len(feat.agent_text.split()) >= 6

            if risk_score >= cfg.tier2_review_threshold:
                top_feats = self._top_feature_reasons(X_full[idx], best_risk_idx)
                turn_id, excerpt = self._find_most_risky_agent_turn(
                    transcript, norm_turns, best_risk_idx
                )
                severity = (
                    Severity.HIGH
                    if risk_score >= cfg.tier2_block_threshold
                    else Severity.MEDIUM
                )
                cat = _CLASS_TO_CATEGORY[self._classes[best_risk_idx]]
                desc = _CLASS_DESCRIPTIONS[self._classes[best_risk_idx]]
                explain_reasons.append(
                    f"{self._classes[best_risk_idx]} risk={risk_score:.2f} "
                    f"(confidence={confidence:.2f}); drivers: {', '.join(top_feats) or 'prototype_match'}"
                )
                violations.append(
                    Violation(
                        tier="tier2",
                        rule_id=f"T2_{self._classes[best_risk_idx]}",
                        category=cat,
                        severity=severity,
                        turn_id=turn_id,
                        redacted_excerpt=excerpt,
                        reason=f"{desc} Top drivers: {', '.join(top_feats) or 'semantic similarity'}",
                        confidence=round(confidence, 4),
                        evidence={
                            "risk_score": round(risk_score, 4),
                            "class_probabilities": {
                                cls_name: round(float(probs[c_i]), 4)
                                for c_i, cls_name in enumerate(self._classes)
                            },
                            "prototype_similarities": proto_sims,
                            "top_drivers": top_feats,
                            "vocab_coverage": round(vocab_cov, 4),
                        },
                    )
                )

            if low_asr_present and (risk_score >= cfg.low_asr_review_score_floor or low_vocab_cov):
                low_turns = [
                    t.turn_id
                    for t in transcript.turns
                    if t.asr_confidence < cfg.min_asr_confidence_threshold
                ]
                explain_reasons.append(
                    f"Low ASR confidence ({min_asr:.2f} < {cfg.min_asr_confidence_threshold:.2f}) "
                    f"with elevated semantic uncertainty (risk={risk_score:.2f}, vocab_cov={vocab_cov:.2f})."
                )
                violations.append(
                    Violation(
                        tier="tier2",
                        rule_id="T2_LOW_ASR_UNCERTAINTY",
                        category=ViolationCategory.LOW_ASR_EPISTEMIC_UNCERTAINTY,
                        severity=Severity.MEDIUM,
                        turn_id=low_turns[0] if low_turns else None,
                        redacted_excerpt="",
                        reason=(
                            "Degraded ASR transcription confidence combined with semantic uncertainty "
                            "requires human audit review."
                        ),
                        confidence=round(1.0 - min_asr, 4),
                        evidence={
                            "min_asr_confidence": round(min_asr, 4),
                            "low_asr_turns": low_turns,
                            "vocab_coverage": round(vocab_cov, 4),
                        },
                    )
                )

            results.append(
                Tier2Result(
                    risk_score=round(risk_score, 4),
                    confidence=round(confidence, 4),
                    predicted_class=pred_cls,
                    vocab_coverage=round(vocab_cov, 4),
                    prototype_similarities=proto_sims,
                    violations=violations,
                    explainability_reasons=explain_reasons,
                )
            )

        return results
