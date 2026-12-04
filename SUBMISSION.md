Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Rounak Acharyya
Institution & Roll Identifier: VIT-AP University | 23BCE7957
GitHub Repository Link: https://github.com/rounak-acharyya/yubi-challenge-voice-guard
Target Commit Hash: 2fbf991b39a22491a6332c66f097d30d2f5db21b

## 1. Problem Definition
Autonomous voice agents executing financial collections, loan sales, and advisory calls at 100k+ calls/day (~1.16 calls/s mean, ~12–50 calls/s burst) risk PII/PCI leaks over noisy ASR, unverified account disclosures, unauthorized return/waiver promises, harassment, ignored opt-outs/distress, and subtle coercion. Auditing this scale requires zero-false-negative deterministic guardrails paired with a fast offline semantic scorer—operating without external LLM APIs.

## 2. Solution Approach with usecase
1. **Normalize**: Validate strict turn schemas (`speaker`, monotonic timestamps, `asr_confidence`), fold Unicode homoglyphs/zero-width characters, and collapse spoken digits/Hinglish fillers into a dual lexical and compact-code view.
2. **Tier 1 Guardrails & FSM**: Enforce Luhn (PCI) and Verhoeff (Aadhaar) checksums, PAN/OTP/IFSC rules, negation-aware promise/threat checks, and a finite-state machine gating account disclosures behind `disclosure -> consent -> verification` while enforcing opt-out/distress escalation.
3. **Tier 2 Semantic Scorer**: Score transcripts for subtle policy drift, psychological coercion, or hallucinations with calibrated probabilities and feature drivers.
4. **Verdict**: Stream redacted `PASS`/`FLAG_REVIEW`/`HARD_BLOCK` JSONL verdicts via chunked multiprocessing.

**Trade-off & Rationale**: Deterministic Tier 1 plus offline linear/TF-IDF Tier 2 eliminates LLM API latency while guaranteeing hard invariants and linear explainability.

## 3. User Interface Design wherever applicable
As a headless batch/streaming audit service, interfaces consist of the `voice-audit` CLI (`train`, `audit`, `bench`), JSON `PolicyConfig`, and redacted `AuditVerdict` JSONL records detailing FSM states and ranked drivers for compliance review queues.

## 4. System Architecture & Technical Approach
Verification maps normalized transcript $T$ to $V=(\text{action}, r, S_{\text{final}}, E)$ where $S_{\text{final}}$ is the terminal state of a finite-state transducer over `{INIT, DISCLOSURE_GIVEN, CONSENT_OBTAINED, IDENTITY_VERIFIED, ACCOUNT_ACCESS_READY, OPT_OUT_TRIGGERED, DISTRESS_TRIGGERED, ESCALATED_OR_CLOSED, VIOLATION_DETECTED}`.
- **Tier 1**: Pre-compiled linear-time regexes, Verhoeff dihedral tables, Luhn mod-10 validation, and a 3-turn agent sliding window.
- **Tier 2**: Dual word $(1,2)$ + char $(3,5)$ TF-IDF with 6 bounded $[0,1]$ behavioral features (urgency, hedging, positive escalation slope, numeric contradiction, pushback persistence, emphasis), classified by L2 `LogisticRegression` (`C=0.75`) + sigmoid `CalibratedClassifierCV` (`ECE=0.0175`, `Brier=0.0006`) and class prototypes.
- **Concurrency**: `BatchAuditor` (`ProcessPoolExecutor`, `OPENBLAS_NUM_THREADS=1`) preloads models per worker and streams chunked JSONL, alongside `audit_stream_async`.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants**: (1) **Tier Dominance**: Tier 1 failures always yield `HARD_BLOCK`; Tier 2 can only escalate. (2) **Zero Raw PII Leakage**: Hypothesis tests prove unmasked PAN/Aadhaar/Luhn cards never appear in serialized outputs. (3) **Fail-Closed & Deterministic**: Corrupt JSON, invalid roles, or non-monotonic timestamps emit `FLAG_REVIEW` (`SCHEMA_INTEGRITY_ERROR`); single/multi-worker outputs match deterministically.
- **Edge Cases**: Homoglyphs, zero-width markers, Hinglish spoken digits/fillers (`matlab`, `you know`, `triple`), split-turn card/Aadhaar leaks, `barge_in` interrupts, caller prompt injections, soft opt-out/distress bypasses, toll-free/masked traps, and hypothetical disclaimers.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment**: Windows, Python 3.13 (`scikit-learn==1.6.1`, `pydantic==2.10.6`, 4 workers, `chunk_size=2000`; `Dockerfile` uses `python:3.11-slim`).
- **100k-Call Benchmark** (70% safe, 20% Tier-1, 10% Tier-2): `51.57 s`, **`1,939 calls/sec`**, `p50=1.82 ms`, `p95=2.02 ms`, `p99=2.33 ms`, F1=`1.00`.
- **OOD & Real Data**: 600-call OOD `SAFE` F1=`0.997` (`FPR=0`), `UNSAFE` F1=`0.999` (`FNR=0.002`); `29/29` `pytest` pass. Across 1,208 real human dialogues (`ABCD`, `datadhara`, `Lakshan2003`): 0 crashes, `98.4%` PASS, `0.5%` Tier-2 review, plus real PIN-solicitation catches.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs**: Linear TF-IDF trades transformer coreference reasoning for offline speed, reproducibility, and exact feature attribution; multiprocessing avoids the GIL at ~60 MB/worker.
- **10x Scale (1M+ calls/day)**: IPC pickling and JSONL disk I/O become bottlenecks. Remediation: shard Kafka streams across stateless pods, enable `short_circuit_tier2_on_tier1_block=True`, and write Parquet audit logs.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Antigravity AI assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaws & Fixes**:
  1. **Zero-Centering Confounding**: `StandardScaler` shifted `0.0` urgency negative, inverting negative hallucination weights into `+0.52` false positives (`40.7%` benign FPR). Fixed by replacing with uncentered `[0,1]` scaling, removing spurious turn-count/ASR features from risk scoring, and pruning stopwords.
  2. **Cross-Turn Punctuation Stripping**: Running `_OTP_SOLICIT_RE` on stripped `compact_codes` across split-turn windows bridged `"date of birth."` + `"keep your PIN"` into `17,625` false positives. Fixed by scoping lexical solicitation checks to single-turn `norm.lexical`.
  3. **Split-Chunk Bounds**: Hypothesis caught `split_pos=4` leaving a 12-digit card suffix missed by `\b\d{3,10}\b`. Fixed by widening to `\b\d{2,15}\b`.
