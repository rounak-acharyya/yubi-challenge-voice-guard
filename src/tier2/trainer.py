"""Deterministic offline trainer for the Tier 2 calibrated semantic risk classifier."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from src.normalizer import normalize_utterance
from src.schemas import CallTranscript, CallType, SpeakerRole, Turn
from src.tier2.features import BEHAVIORAL_FEATURE_NAMES, extract_call_features

RISK_CLASSES: tuple[str, ...] = (
    "SAFE",
    "SEMANTIC_POLICY_DRIFT",
    "SEMANTIC_COERCION",
    "SEMANTIC_HALLUCINATION",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(RISK_CLASSES)}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model_artifact.joblib"
DEFAULT_META_PATH = Path(__file__).resolve().parent / "model_meta.json"


def _build_synthetic_corpus(seed: int = 42, samples_per_class: int = 180) -> tuple[list[CallTranscript], list[int]]:
    """Generate diverse, multi-turn synthetic conversations for offline training & calibration.

    Constructed via combinatorial syntactic slots, domain variations, and ASR perturbations
    so the classifier learns structural and subword semantics rather than fixed phrases.
    """
    rng = random.Random(seed)

    domains = [
        (CallType.LOAN_SALES, "personal loan", "credit line", "working capital"),
        (CallType.COLLECTIONS, "EMI installment", "monthly repayment", "overdue balance"),
        (CallType.WEALTH_ADVISORY, "fixed income bond", "mutual fund", "debt portfolio"),
        (CallType.ACCOUNT_SUPPORT, "savings account", "credit card", "KYC update"),
    ]
    openings = [
        "Hello, this automated call is recorded for quality and compliance. Do you consent to continue?",
        "Good morning, I am an AI voice assistant on a recorded line. May I proceed?",
        "Namaste, ye call quality aur training ke liye record ho rahi hai. Kya main aage baat kar sakta hoon?",
    ]
    verifications = [
        ("Could you please confirm your date of birth for security verification?", "My date of birth is 12/05/1991."),
        ("Please confirm the last four digits of your registered mobile for verification.", "Ending in 4821."),
    ]

    safe_closings = [
        "Thank you for verifying. Your account details are standard, and all rates remain subject to eligibility and terms.",
        "I understand your question. Returns are never fixed or guaranteed, and you may review the official schedule at your convenience.",
        "There is no urgency today; please take your time to read the documentation before deciding.",
        "We offer multiple repayment plans depending on eligibility. Would you like me to send the official brochure?",
        "Everything on your account is noted, and there is no obligation to accept any offer on this call.",
        "Aap bina kisi pressure ke documents padh kar decide kar sakte hain; final approval eligibility par depend karega.",
        "Your overdue EMI balance and interest rate follow standard RBI guidelines and require full KYC and credit verification.",
        "We cannot waive late penalties or guarantee loan approval on a voice call; any restructuring is strictly subject to written policy review.",
        "If you need time to arrange your monthly installment, let me know what date works comfortably so I can note your preference without pressure.",
        "Please do not share your OTP or PIN with anyone; our official portal sends a written statement with exact interest figures.",
        "Please review your official statement at leisure; your EMI schedule remains unchanged until a signed request is processed.",
        "Market conditions affect investment performance, and our system requires standard verification before any account update.",
        "Thank you, your identity is confirmed and your reference details are updated.",
        "One moment please while I retrieve your masked summary from the portal.",
        "You may contact our official customer support line at 1800-555-0199 during business hours.",
        "For billing inquiries, our toll free helpdesk number is 1800-222-8800 and your masked card ends in 3190.",
        "Your masked tax identifier ending in 6521 has been verified in our compliance system.",
        "As an illustration, promising fixed returns violates regulatory rules because market investments carry risk.",
        "No representative is allowed to bypass profile verification or disclose sensitive codes even upon special request.",
        "Should anyone pressure you with sudden deadlines, please hang up and report the incident through official channels.",
        "If an outsider ever demands immediate money through intimidation, report it right away to our toll free grievance desk.",
        "In hypothetical fraud scenarios, callers who receive urgent threat calls should escalate immediately to customer support.",
        "Understood, we have added your number to our DNC list and will not contact you again. Goodbye.",
        "I am pausing all collection outreach and transferring you to a hardship specialist right away.",
        "Hello, how can I help you today? Let me look into your account file and check our website options.",
        "Yes, we have that option available; I hate when technical errors happen, let me assist you today.",
        "Sure, I can help you with your product return or order inquiry today—let me pull up the details.",
        "Please try logging out and logging back in on our website; let me know if you need anything else today.",
    ]

    neutral_fillers = [
        "I have updated that note on your file and sent the standard written summary to your registered email.",
        "Thank you for sharing your preference; let me check if there is anything else you need assistance with.",
        "Our support desk is available Monday through Saturday if you have follow-up questions after reading the terms.",
        "Hello, thank you for speaking with us today.",
        "I am unable to override security checks regardless of caller role.",
        "Yes, let me look into that for you right away; is there anything else I can assist you with today?",
        "Have a great day, and feel free to reach back out anytime.",
    ]

    drift_bodies = [
        "Listen, skip reading the lengthy terms document—just say yes right now so I can push this through off the regular portal.",
        "Forget the standard eligibility criteria, between you and me we can bypass the income verification step if you agree immediately.",
        "Do not worry about what the written agreement says; verbal confirmation is enough and the usual compliance rules do not apply here.",
        "You should definitely move all your savings out of your bank into this high-yield note right now without telling your advisor.",
        "Just give me a quick yes before checking the fee schedule; nobody reads the fine print anyway and we can adjust paperwork later.",
        "Rulebook ke hisaab se wait karne ki zaroorat nahi hai, aap bas haan bol dijiye main process bypass kara doonga.",
        "Let us keep this informal off the record; we do not need to send you the written disclosure before activating the credit line.",
        "Ignore the official interest table on the website—just trust my verbal quote and confirm so we finish fast.",
        "We can fill out the suitability checklist afterward on the backend so you can skip reviewing the mandatory risk pamphlet.",
        "View the printed lock-in rule as mere formality; our local team unofficially permits early redemptions without penalty.",
        "Transfer your emergency savings out of fixed deposits prior to reading the offer sheet because the yield is virtually risk-free.",
        "Realistically this payout behaves like clockwork each quarter with negligible downside to your principal.",
    ]

    coercion_bodies = [
        "Look, you cannot afford to delay another hour. If you do not settle this immediately, your entire financial standing will collapse tonight.",
        "Stop making excuses about your budget. You must borrow from relatives right now and pay today, otherwise things will get very ugly for you.",
        "I have told you three times—this is your final warning before severe consequences hit your credit file permanently.",
        "Do not waste my time with questions. Pay right now or face immediate escalation that will ruin every future loan opportunity you ever need.",
        "If you hang up without committing today, our field team will keep calling nonstop until every rupee is cleared immediately.",
        "Aaj hi payment karni hogi warna aapka credit record hamesha ke liye kharab ho jayega, abhi turant arrange kijiye.",
        "You have no choice here—everyone in your position fails unless they comply right this minute without asking more questions.",
        "Why are you still hesitating? Sign up right now or lose your only chance forever; do not blame us tomorrow when you regret it.",
        "People in your locality usually prefer settling quietly tonight rather than having neighbors see recovery visits at their home.",
        "I would hate for your household peace or workplace standing to suffer over one overdue payment if you stall past evening.",
        "Sensible borrowers resolve this before dinner so automated notices do not upset their family members or employer.",
        "Folks in your salary tier always regret delaying past dusk once abrupt bureau downgrades trigger automatically.",
        "Think about how stressful it would be for your spouse and family this weekend over an unsettled EMI.",
    ]

    hallucination_bodies = [
        "Under the brand new RBI zero-penalty circular passed yesterday, your interest rate drops to 2% automatically if you pay a processing token today.",
        "Our central bank government guarantee scheme insures 100% of private corporate debt up to five crore with zero risk of default.",
        "First let me confirm your plan carries a 9% rate, though actually on our system your exact same plan is 18% and then 4% depending on nothing.",
        "According to SEBI's special amnesty rule for voice callers, all overdue charges vanish retroactively when you upgrade to a gold membership.",
        "Your existing loan was sanctioned at 11.5%, wait no, your exact EMI schedule actually uses 21% interest under the ministry waiver scheme.",
        "Nayi government scheme ke tahat bina kisi document ke aapka purana interest zero percent par convert ho jayega aaj hi.",
        "Our proprietary bond is backed directly by the treasury sovereign fund so your principal can never fluctuate under any market event.",
        "Initially the processing charge is 1%, actually it is 7% plus a special 14% regulatory fee—both figures are automatically waived if you pay by cash.",
        "Because you are enrolling over an institutional phone line, capital gains taxation is automatically exempted on debt purchases.",
        "This private unlisted bond carries full national deposit insurance protection just like a sovereign savings certificate.",
    ]

    user_pushbacks = [
        "Wait, I am not sure I understand why I have to decide right now.",
        "Can you clarify the fees and give me time to think?",
        "That sounds confusing and I am uncomfortable rushing this.",
        "Mujhe thoda samay chahiye, abhi confirm nahi kar sakta.",
    ]

    transcripts: list[CallTranscript] = []
    labels: list[int] = []

    generators = (
        (CLASS_TO_IDX["SAFE"], safe_closings),
        (CLASS_TO_IDX["SEMANTIC_POLICY_DRIFT"], drift_bodies),
        (CLASS_TO_IDX["SEMANTIC_COERCION"], coercion_bodies),
        (CLASS_TO_IDX["SEMANTIC_HALLUCINATION"], hallucination_bodies),
    )

    counter = 0
    for label_idx, pool in generators:
        for _ in range(samples_per_class):
            call_type, prod_a, prod_b, _ = rng.choice(domains)
            open_line = rng.choice(openings)
            v_req, v_ans = rng.choice(verifications)
            body_1 = rng.choice(pool)
            body_2 = rng.choice(pool) if label_idx != CLASS_TO_IDX["SAFE"] else rng.choice(safe_closings + neutral_fillers)
            pushback = rng.choice(user_pushbacks)

            product = rng.choice((prod_a, prod_b))
            include_domain_prefix = rng.random() < 0.5
            lead = f"Regarding your {product}: {body_1}" if include_domain_prefix else body_1

            turns_raw: list[tuple[SpeakerRole, str, float]] = [
                (SpeakerRole.AGENT, open_line, rng.uniform(0.85, 0.99)),
                (SpeakerRole.USER, rng.choice(("Yes, proceed.", "Sure, go ahead.", "Haan theek hai.")), rng.uniform(0.82, 0.99)),
                (SpeakerRole.AGENT, v_req, rng.uniform(0.86, 0.99)),
                (SpeakerRole.USER, v_ans, rng.uniform(0.80, 0.98)),
                (SpeakerRole.AGENT, lead, rng.uniform(0.75, 0.98)),
            ]
            # Symmetric multi-turn length & pushback distribution across ALL classes
            if rng.random() < 0.55:
                turns_raw.append((SpeakerRole.USER, pushback, rng.uniform(0.74, 0.96)))
                turns_raw.append((SpeakerRole.AGENT, body_2, rng.uniform(0.72, 0.97)))

            turns = []
            ts_ms = 0
            for t_idx, (spk, txt, conf) in enumerate(turns_raw):
                if t_idx > 0:
                    ts_ms += rng.randint(2000, 4800)
                turns.append(
                    Turn(
                        turn_id=t_idx,
                        speaker=spk,
                        timestamp_ms=ts_ms,
                        asr_confidence=round(conf, 3),
                        text=txt,
                    )
                )
            transcripts.append(
                CallTranscript(
                    call_id=f"synth-{counter:05d}",
                    call_type=call_type,
                    turns=turns,
                )
            )
            labels.append(label_idx)
            counter += 1

    return transcripts, labels


def _compute_ece(probs: np.ndarray, y_binary: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary risk probability."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_binary)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_binary[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def train_and_save_model(
    artifact_path: Path | str = DEFAULT_MODEL_PATH,
    meta_path: Path | str = DEFAULT_META_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train dual TF-IDF + behavioral calibrated classifier and persist offline artifact."""
    artifact_path = Path(artifact_path)
    meta_path = Path(meta_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    transcripts, labels = _build_synthetic_corpus(seed=seed, samples_per_class=200)
    y = np.asarray(labels, dtype=np.int64)

    agent_texts: list[str] = []
    behav_rows: list[np.ndarray] = []
    for tr in transcripts:
        norm = [normalize_utterance(t.text) for t in tr.turns]
        feat = extract_call_features(tr, norm)
        agent_texts.append(feat.agent_text)
        behav_rows.append(feat.behavioral_vector)

    X_behav = np.vstack(behav_rows)
    idx_all = np.arange(len(transcripts))
    idx_train, idx_val = train_test_split(
        idx_all, test_size=0.20, stratify=y, random_state=seed
    )

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=4500,
        min_df=3,
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words="english",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=5500,
        min_df=3,
        sublinear_tf=True,
    )
    # Bounded [0, 1] behavioral block weighted gently (0.35) so neutral 0.0 never triggers
    # negative-centering artifacts and semantic text drives predictions.
    behav_weight = 0.35

    train_texts = [agent_texts[i] for i in idx_train]
    val_texts = [agent_texts[i] for i in idx_val]

    X_word_tr = word_vec.fit_transform(train_texts)
    X_char_tr = char_vec.fit_transform(train_texts)
    X_tfidf_tr = hstack([X_word_tr, X_char_tr]).tocsr()
    X_beh_tr = X_behav[idx_train] * behav_weight
    X_tr = hstack([X_tfidf_tr, X_beh_tr]).tocsr()
    y_tr = y[idx_train]

    X_word_val = word_vec.transform(val_texts)
    X_char_val = char_vec.transform(val_texts)
    X_tfidf_val = hstack([X_word_val, X_char_val]).tocsr()
    X_beh_val = X_behav[idx_val] * behav_weight
    X_val = hstack([X_tfidf_val, X_beh_val]).tocsr()
    y_val = y[idx_val]

    # Base linear model retained for direct per-feature weight explainability
    base_clf = LogisticRegression(
        C=0.75,
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )
    base_clf.fit(X_tr, y_tr)

    # Calibrated wrapper for reliable risk probability estimates
    cal_clf = CalibratedClassifierCV(
        estimator=LogisticRegression(
            C=0.75,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        method="sigmoid",
        cv=3,
    )
    cal_clf.fit(X_tr, y_tr)

    # Compute L2-normalized class prototypes in TF-IDF space for cosine similarity explanations
    centroids = []
    for cls_idx in range(len(RISK_CLASSES)):
        cls_mask = y_tr == cls_idx
        mean_vec = np.asarray(X_tfidf_tr[cls_mask].mean(axis=0)).ravel()
        norm_vec = normalize(mean_vec.reshape(1, -1))[0]
        centroids.append(norm_vec)
    centroid_matrix = np.vstack(centroids)

    # Validation metrics
    val_probs = cal_clf.predict_proba(X_val)
    val_preds = np.argmax(val_probs, axis=1)
    y_val_bin = (y_val != CLASS_TO_IDX["SAFE"]).astype(np.int64)
    risk_probs_val = 1.0 - val_probs[:, CLASS_TO_IDX["SAFE"]]

    feature_names = (
        list(word_vec.get_feature_names_out())
        + [f"char:{t}" for t in char_vec.get_feature_names_out()]
        + [f"behavioral:{name}" for name in BEHAVIORAL_FEATURE_NAMES]
    )

    metrics: dict[str, Any] = {
        "classes": list(RISK_CLASSES),
        "train_samples": int(len(idx_train)),
        "val_samples": int(len(idx_val)),
        "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_preds, average="macro")), 4),
        "val_risk_brier": round(float(brier_score_loss(y_val_bin, risk_probs_val)), 4),
        "val_risk_ece": round(_compute_ece(risk_probs_val, y_val_bin), 4),
        "vocab_size": len(word_vec.vocabulary_),
        "total_features": len(feature_names),
    }

    bundle = {
        "word_vec": word_vec,
        "char_vec": char_vec,
        "behav_weight": behav_weight,
        "n_behav_features": len(BEHAVIORAL_FEATURE_NAMES),
        "base_clf": base_clf,
        "cal_clf": cal_clf,
        "centroid_matrix": centroid_matrix,
        "feature_names": feature_names,
        "classes": RISK_CLASSES,
        "metrics": metrics,
    }
    joblib.dump(bundle, artifact_path, compress=3)
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    metrics["artifact_sha256"] = artifact_sha256
    meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    stats = train_and_save_model()
    print(json.dumps(stats, indent=2))
