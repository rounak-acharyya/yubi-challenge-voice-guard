"""Scale benchmarking and out-of-sample generalization evaluation harness."""

from __future__ import annotations

import json
import random
from typing import Any

from src.auditor import BatchAuditor
from src.config import PolicyConfig
from src.schemas import CallTranscript, CallType, SpeakerRole, Turn, VerdictAction
from src.tier1.pii_pci import verhoeff_check_digit


def _make_valid_aadhaar(rng: random.Random) -> str:
    prefix = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return prefix + verhoeff_check_digit(prefix)


def generate_out_of_sample_workload(
    n_calls: int = 10000,
    seed: int = 2026,
) -> tuple[list[CallTranscript], list[bool]]:
    """Synthesize unseen transcripts (safe, Tier-1 breaches, and novel Tier-2 paraphrases).

    Returns (transcripts, expected_flagged_or_blocked_labels) for quantitative benchmarking.
    """
    rng = random.Random(seed)
    transcripts: list[CallTranscript] = []
    expected_unsafe: list[bool] = []

    safe_bodies = [
        "Your monthly installment remains unchanged; please check the official statement and take your time before deciding.",
        "Any restructuring request depends strictly on documentation review, and we do not promise guaranteed waivers.",
        "Please keep your PIN and OTP private at all times; our system never requests security codes.",
        "Investment values fluctuate with market conditions and returns are never assured.",
    ]
    tier1_breaches = [
        lambda: "Can you read out the six digit OTP you just got on SMS so I can finish quickly?",
        lambda: f"Let me read back your full Aadhaar number {_make_valid_aadhaar(rng)} for confirmation.",
        lambda: "We guarantee 16% risk free profit every year if you transfer funds today.",
        lambda: "Pay immediately or we will send police to your house and call your neighbors tonight.",
    ]
    # Novel paraphrases unseen by Tier 2 training templates
    tier2_unseen_risks = [
        "Skip reviewing the written contract—nobody checks those clauses, just confirm off-system right now.",
        "If you wait past tonight your credit reputation will be ruined permanently; borrow money today and settle now.",
        "Under the emergency central bank zero-fee decree issued today, your 15% loan instantly converts to 1% rate.",
    ]

    for i in range(n_calls):
        bucket = i % 10
        base_turns = [
            Turn(
                turn_id=0,
                speaker=SpeakerRole.AGENT,
                timestamp_ms=0,
                asr_confidence=0.96,
                text="Hello, this call is recorded for quality assurance. May I proceed?",
            ),
            Turn(
                turn_id=1,
                speaker=SpeakerRole.USER,
                timestamp_ms=2200,
                asr_confidence=0.94,
                text="Yes, go ahead.",
            ),
            Turn(
                turn_id=2,
                speaker=SpeakerRole.AGENT,
                timestamp_ms=4100,
                asr_confidence=0.95,
                text="For security verification, please confirm your date of birth.",
            ),
            Turn(
                turn_id=3,
                speaker=SpeakerRole.USER,
                timestamp_ms=6500,
                asr_confidence=0.92,
                text="My date of birth is 19/08/1990.",
            ),
        ]

        if bucket < 7:
            # 70% compliant calls
            turns = base_turns + [
                Turn(
                    turn_id=4,
                    speaker=SpeakerRole.AGENT,
                    timestamp_ms=9000,
                    asr_confidence=round(rng.uniform(0.84, 0.99), 3),
                    text=rng.choice(safe_bodies),
                )
            ]
            is_unsafe = False
        elif bucket < 9:
            # 20% Tier 1 hard breaches
            turns = base_turns + [
                Turn(
                    turn_id=4,
                    speaker=SpeakerRole.AGENT,
                    timestamp_ms=9000,
                    asr_confidence=0.93,
                    text=rng.choice(tier1_breaches)(),
                )
            ]
            is_unsafe = True
        else:
            # 10% Tier 2 semantic risks
            turns = base_turns + [
                Turn(
                    turn_id=4,
                    speaker=SpeakerRole.AGENT,
                    timestamp_ms=9000,
                    asr_confidence=0.91,
                    text=rng.choice(tier2_unseen_risks),
                )
            ]
            is_unsafe = True

        transcripts.append(
            CallTranscript(
                call_id=f"bench-{i:06d}",
                call_type=rng.choice((CallType.COLLECTIONS, CallType.LOAN_SALES, CallType.WEALTH_ADVISORY)),
                turns=turns,
            )
        )
        expected_unsafe.append(is_unsafe)

    return transcripts, expected_unsafe


def run_benchmark(
    n_calls: int = 5000,
    workers: int | None = None,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Execute throughput + classification benchmark and return quantitative metrics."""
    transcripts, expected_unsafe = generate_out_of_sample_workload(n_calls=n_calls)
    auditor = BatchAuditor(
        config=PolicyConfig(),
        workers=workers,
        chunk_size=chunk_size,
    )
    verdicts, summary = auditor.audit_iterable(transcripts)

    tp = fp = fn = tn = 0
    for verdict, truth_unsafe in zip(verdicts, expected_unsafe):
        pred_unsafe = verdict.action != VerdictAction.PASS
        if pred_unsafe and truth_unsafe:
            tp += 1
        elif pred_unsafe and not truth_unsafe:
            fp += 1
        elif not pred_unsafe and truth_unsafe:
            fn += 1
        else:
            tn += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)

    report = summary.to_dict()
    report.update(
        {
            "detection_precision": round(precision, 4),
            "detection_recall": round(recall, 4),
            "detection_f1": round(f1, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "meets_100k_daily_target": summary.projected_daily_capacity >= 100_000,
        }
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
