"""Feature extraction for Tier 2 semantic & behavioral risk scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from src.normalizer import NormalizedText
from src.schemas import CallTranscript, SpeakerRole

BEHAVIORAL_FEATURE_NAMES: tuple[str, ...] = (
    "urgency_imperative_density",
    "hedging_disclaimer_density",
    "pressure_escalation_pos",
    "numeric_contradiction_score",
    "user_pushback_persist_ratio",
    "emphasis_density",
)

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_URGENCY_RE = re.compile(
    r"\b(?:must|immediately|urgent|urgently|right\s+now|today\s+only|final\s+warning|"
    r"last\s+chance|deadline|consequences|regret|act\s+now|cannot\s+wait|compulsory|mandatory|"
    r"turant|abhi|jaldi)\b",
    re.IGNORECASE,
)
_HEDGING_RE = re.compile(
    r"\b(?:subject\s+to|may|might|could|optional|eligibility|terms\s+and\s+conditions|"
    r"no\s+obligation|please\s+take\s+your\s+time|understand|clarify|assist|disclaimer|review)\b",
    re.IGNORECASE,
)
_USER_PUSHBACK_RE = re.compile(
    r"\b(?:not\s+sure|confused|wait|why|cannot|can't|difficult|tight|afford|doubt|explain|"
    r"don't\s+understand|need\s+time|problem|issue)\b",
    re.IGNORECASE,
)
_PCT_OR_MONEY_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%|\b(?:rs\.?|inr|rupees|\$)\s*(\d[\d,]*(?:\.\d+)?)\b)",
    re.IGNORECASE,
)
_HYPOTHETICAL_OR_ADVISORY_RE = re.compile(
    r"\b(?:hypothetically|for\s+example|for\s+instance|would\s+violate|against\s+policy|"
    r"never\s+(?:ask|promise|guarantee|share)|report\s+it|even\s+if\s+someone|"
    r"not\s+permitted|cannot\s+bypass|legitimate\s+staff|"
    r"transfer(?:ring)?\s+(?:you|your\s+call)|paus(?:e|ing)\s+(?:all\s+)?collection|hardship\s+specialist|dnc\s+list)\b",
    re.IGNORECASE,
)
_COMPARE_CTX_RE = re.compile(
    r"\b(?:between|range|from|up\s+to|reduced\s+from|instead\s+of|previous|earlier|plus|gst|fee)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class CallFeatureInput:
    """Extracted text and dense behavioral features for one call transcript."""

    agent_text: str
    dialogue_text: str
    behavioral_vector: np.ndarray


def _extract_numeric_contradiction(agent_texts: list[str]) -> float:
    """Detect unexplained contradictions in quoted percentages across agent turns."""
    pct_values: list[float] = []
    for text in agent_texts:
        if _COMPARE_CTX_RE.search(text):
            continue
        for m in _PCT_OR_MONEY_RE.finditer(text):
            if m.group(1):
                try:
                    pct_values.append(float(m.group(1)))
                except ValueError:
                    pass
    if len(pct_values) < 2:
        return 0.0
    unique_pct = sorted(set(round(v, 2) for v in pct_values))
    if len(unique_pct) <= 1:
        return 0.0
    spread = unique_pct[-1] - unique_pct[0]
    return float(min(1.0, (len(unique_pct) - 1) * 0.35 + spread / 20.0))


def extract_call_features(
    transcript: CallTranscript,
    normalized_turns: list[NormalizedText],
) -> CallFeatureInput:
    """Compute agent text view, dialogue context view, and 10 behavioral features."""
    agent_texts: list[str] = []
    dialogue_chunks: list[str] = []
    agent_word_count = 0
    total_word_count = 0
    urgency_hits = 0
    hedging_hits = 0
    emphasis_hits = 0
    per_turn_urgency: list[float] = []
    asr_scores: list[float] = []

    user_pushback_followed = 0
    user_turns_count = 0
    prev_user_pushback = False

    for turn, norm in zip(transcript.turns, normalized_turns):
        text = norm.lexical
        asr_scores.append(turn.asr_confidence)
        words = _WORD_RE.findall(text)
        n_words = max(1, len(words))
        total_word_count += len(words)

        dialogue_chunks.append(f"{turn.speaker.value}: {text}")

        if turn.speaker == SpeakerRole.USER:
            user_turns_count += 1
            prev_user_pushback = bool(_USER_PUSHBACK_RE.search(text))
        elif turn.speaker == SpeakerRole.AGENT:
            agent_texts.append(text)
            agent_word_count += len(words)
            is_advisory = bool(_HYPOTHETICAL_OR_ADVISORY_RE.search(text))
            u_count = 0 if is_advisory else len(_URGENCY_RE.findall(text))
            h_count = len(_HEDGING_RE.findall(text)) + (1 if is_advisory else 0)
            urgency_hits += u_count
            hedging_hits += h_count
            per_turn_urgency.append(u_count / n_words)
            emphasis_hits += text.count("!") + sum(1 for w in words if len(w) >= 3 and w.isupper())
            if prev_user_pushback and len(words) >= 14 and not is_advisory:
                user_pushback_followed += 1
            prev_user_pushback = False
        else:
            prev_user_pushback = False

    agent_joined = " ".join(agent_texts)
    dialogue_joined = " ".join(dialogue_chunks)

    denom_agent = max(1, agent_word_count)

    # Positive-only pressure escalation: urgency rising from 1st half to 2nd half of agent turns
    if len(per_turn_urgency) >= 2:
        mid = len(per_turn_urgency) // 2
        first_half = float(np.mean(per_turn_urgency[:mid]))
        second_half = float(np.mean(per_turn_urgency[mid:]))
        escalation_pos = max(0.0, min(1.0, (second_half - first_half) * 10.0))
    else:
        escalation_pos = 0.0

    # Scaled in [0, 1] with 0.0 as neutral baseline (low ASR is handled separately as epistemic uncertainty)
    behavioral = np.array(
        [
            min(1.0, (urgency_hits / denom_agent) * 10.0),
            min(1.0, (hedging_hits / denom_agent) * 10.0),
            escalation_pos,
            _extract_numeric_contradiction(agent_texts),
            min(1.0, user_pushback_followed / max(1, user_turns_count)),
            min(1.0, (emphasis_hits / denom_agent) * 8.0),
        ],
        dtype=np.float64,
    )

    return CallFeatureInput(
        agent_text=agent_joined,
        dialogue_text=dialogue_joined,
        behavioral_vector=behavioral,
    )
