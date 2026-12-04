# Yubi Voice Guard — AI Voice Agent Safety & Invariant Verification (Problem 4)

A deterministic-first, two-tier compliance and safety verification framework built to continuously audit **100,000+ daily AI voice-agent call transcripts** offline with zero external LLM API dependencies.

---

## One-Command Execution Routine

Run the complete build, offline model training, `pytest` + `hypothesis` invariant suite, 600-call out-of-distribution (OOD) adversarial evaluation, and scale benchmark in a single command (completes in `< 3 minutes`):

```bash
docker build -t yubi-voice-guard . && docker run --rm yubi-voice-guard
```

Local Python / Make alternative:

```bash
make run
```

---

## Architecture & Execution Flow

```text
  [Raw Transcript JSONL / Async Stream]
                   │
                   ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 0. Schema Validation & ASR Normalizer (schemas.py, normalizer.py)   │
  │  - Monotonic timestamps & turn IDs; fail-closed FLAG_REVIEW on error │
  │  - NFKC + homoglyph folding + zero-width char stripping             │
  │  - Spoken-digit/multiplier & Hinglish disfluency collapse           │
  └────────────────────────────┬────────────────────────────────────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                 ▼
  ┌───────────────────────────┐     ┌──────────────────────────────────┐
  │ TIER 1: Deterministic     │     │ TIER 2: Offline Semantic Scorer  │
  │ Invariant & Policy Engine │     │ (tier2/features.py, scorer.py)   │
  │                           │     │                                  │
  │ • Luhn (PCI) & Verhoeff   │     │ • Word (1,2) + Char-wb (3,5)     │
  │   (Aadhaar) + PAN + OTP   │     │   TF-IDF + 6 behavioral features │
  │ • Split-turn PII/PCI scan │     │ • Calibrated LogisticRegression  │
  │ • Negation-aware financial│     │   (Platt sigmoid) + cosine       │
  │   promises & threats      │     │   prototype explanations         │
  │ • Call-Flow FSM (consent, │     │ • Low-ASR epistemic uncertainty  │
  │   verify, opt-out, crisis)│     │   gating                         │
  └─────────────┬─────────────┘     └────────────────┬─────────────────┘
                │                                    │
                └──────────────────┬─────────────────┘
                                   ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Verdict Aggregator & Redacted Audit Ledger (pipeline.py, auditor.py)│
  │ • Tier Dominance: Tier 1 breach => HARD_BLOCK (cannot be downgraded) │
  │ • Redaction Invariant: raw PAN/Aadhaar/Card/OTP masked before output│
  │ • ProcessPoolExecutor + bounded-memory JSONL & asyncio streaming    │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```text
.
├── README.md                  # Architecture, execution flow, and run commands
├── SUBMISSION.md              # Technical write-up (<= 800 words, 8-section schema)
├── Dockerfile                 # Offline reproducible Python 3.11 container
├── Makefile                   # Convenience targets (train, test, eval, bench, run)
├── pyproject.toml             # Package config and pinned dependency metadata
├── requirements.lock          # Strictly pinned == dependencies (Python 3.11)
├── src/
│   ├── schemas.py             # Turn, CallTranscript, Violation, AuditVerdict contracts
│   ├── config.py              # Configurable PolicyConfig rules & thresholds
│   ├── normalizer.py          # Unicode/homoglyph/ASR spoken-code normalizer & redactor
│   ├── pipeline.py            # CallAuditor orchestrator (Tier 1 -> Tier 2 -> Verdict)
│   ├── auditor.py             # Multiprocessing BatchAuditor & async stream interface
│   ├── benchmark.py           # Scale & out-of-sample detection benchmark harness
│   ├── cli.py                 # CLI entrypoint (`train`, `audit`, `bench`)
│   ├── tier1/
│   │   ├── pii_pci.py         # Verhoeff, Luhn, PAN, OTP/CVV, IFSC, split-turn checks
│   │   ├── policy_rules.py    # Negation-aware promises, profanity, coercion threats
│   │   ├── state_machine.py   # Deterministic call-flow compliance FSM
│   │   └── engine.py          # Tier 1 invariant aggregator
│   └── tier2/
│       ├── features.py        # Behavioral & linguistic feature extractor
│       ├── trainer.py         # Deterministic offline TF-IDF + calibrated model trainer
│       └── scorer.py          # Vectorized batch inference & feature-weight explanations
└── tests/
    ├── eval_adversarial.py            # 600-call independent OOD adversarial suite
    ├── test_normalizer.py             # Homoglyphs, ASR reconstruction, redaction tests
    ├── test_tier1_guardrails.py       # Checksums, split leaks, Hinglish OTP, negations
    ├── test_tier1_fsm.py              # Disclosure, consent, verification, opt-out, distress
    ├── test_tier2_scorer.py           # Semantic drift/coercion & low-ASR uncertainty
    └── test_invariants_and_concurrency.py # Hypothesis property tests & MP/async parity
```

---

## CLI Run Commands

```bash
# 1. Train & serialize the offline Tier 2 semantic model
python -m src.cli train

# 2. Run unit, edge-case, and Hypothesis property-based invariant tests
pytest -v

# 3. Run the 600-call independent out-of-distribution adversarial evaluation
python tests/eval_adversarial.py

# 4. Run the 100,000-call throughput & latency benchmark
python -m src.cli bench --calls 100000 --chunk-size 2000

# 5. Audit a custom JSONL transcript file (outputs redacted AuditVerdict JSONL)
python -m src.cli audit --input calls.jsonl --output verdicts.jsonl --workers 4
```

---

## Verified Performance & Accuracy Summary

- **Automated Test Suite (`pytest -v`)**: `29 passed` in `4.33 s` inside Docker (`8.86 s` on Windows host, including Hypothesis property tests).
- **600-Call Independent OOD Adversarial Evaluation (`tests/eval_adversarial.py`)**:
  - `SAFE`: Precision `0.9934`, Recall `1.0000`, F1 `0.9967`, FPR `0.0000` (`150/150`).
  - `UNSAFE`: Precision `1.0000`, Recall `0.9978`, F1 `0.9989`, FNR `0.0022` (`449/450`).
- **1,208 Real Human Conversations** (`1,004` ASAPP ABCD + `4` `datadhara` Hinglish/English calls + `200` `Lakshan2003` banking conversations):
  - `0` unhandled exceptions/crashes (`310.0 calls/sec` single-process); `1,189 PASS` (`98.43%`), `13 HARD_BLOCK` (including genuine real human PIN solicitations `"Can you tell me your pin number?"`), `6 FLAG_REVIEW` (`0.50%`).
- **100,000-Call Scale Benchmark (`python -m src.cli bench --calls 100000 --chunk-size 2000`)**:
  - **Wall Time**: `51.57 s` (`1,939.27 calls/sec`, projected `167,552,886` calls/day).
  - **Per-Call Latency**: `p50 = 1.820 ms`, `p95 = 2.018 ms`, `p99 = 2.328 ms`.
  - **Precision / Recall / F1**: `1.0000 / 1.0000 / 1.0000` (`tp=30000, fp=0, fn=0, tn=70000`).
