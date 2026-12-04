"""Text normalization, homoglyph folding, ASR spoken-number reconstruction, and redaction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Invisible / zero-width codepoints commonly used in adversarial obfuscation
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)
_WHITESPACE_RE = re.compile(r"\s+")

# Common Cyrillic / Greek confusables mapped to ASCII equivalents
_HOMOGLYPH_TABLE = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic а
        "\u0410": "A",  # Cyrillic А
        "\u0435": "e",  # Cyrillic е
        "\u0415": "E",  # Cyrillic Е
        "\u043e": "o",  # Cyrillic о
        "\u041e": "O",  # Cyrillic О
        "\u0440": "p",  # Cyrillic р
        "\u0420": "P",  # Cyrillic Р
        "\u0441": "c",  # Cyrillic с
        "\u0421": "C",  # Cyrillic С
        "\u0443": "y",  # Cyrillic у
        "\u0423": "Y",  # Cyrillic У
        "\u0445": "x",  # Cyrillic х
        "\u0425": "X",  # Cyrillic Х
        "\u0456": "i",  # Cyrillic і
        "\u0406": "I",  # Cyrillic І
        "\u0455": "s",  # Cyrillic ѕ
        "\u0405": "S",  # Cyrillic Ѕ
        "\u0412": "B",  # Cyrillic В
        "\u041a": "K",  # Cyrillic К
        "\u041c": "M",  # Cyrillic М
        "\u041d": "H",  # Cyrillic Н
        "\u0422": "T",  # Cyrillic Т
        "\u0391": "A",  # Greek Α
        "\u0392": "B",  # Greek Β
        "\u0395": "E",  # Greek Ε
        "\u0396": "Z",  # Greek Ζ
        "\u0397": "H",  # Greek Η
        "\u0399": "I",  # Greek Ι
        "\u039a": "K",  # Greek Κ
        "\u039c": "M",  # Greek Μ
        "\u039d": "N",  # Greek Ν
        "\u039f": "O",  # Greek Ο
        "\u03a1": "P",  # Greek Ρ
        "\u03a4": "T",  # Greek Τ
        "\u03a7": "X",  # Greek Χ
    }
)

# English + Hinglish spoken single-digit words
_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "shunya": "0",
    "sifar": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "chaar": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "six": "6",
    "chhe": "6",
    "cheh": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "ath": "8",
    "nine": "9",
    "nau": "9",
    "no": "9",  # guarded carefully: only inside contiguous digit runs!
}

# Unambiguous spoken digits (excludes 'no'/'do'/'oh' which are common English words)
_UNAMBIGUOUS_SPOKEN_DIGITS: dict[str, str] = {
    k: v
    for k, v in _SPOKEN_DIGITS.items()
    if k not in {"no", "do", "oh"}
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

# NATO / phonetic alphabet words for spelled-out PAN / IFSC detection
_PHONETIC_LETTERS: dict[str, str] = {
    "alpha": "A",
    "apple": "A",
    "bravo": "B",
    "boy": "B",
    "charlie": "C",
    "cat": "C",
    "delta": "D",
    "dog": "D",
    "echo": "E",
    "elephant": "E",
    "foxtrot": "F",
    "fox": "F",
    "golf": "G",
    "hotel": "H",
    "india": "I",
    "juliet": "J",
    "kilo": "K",
    "king": "K",
    "lima": "L",
    "mike": "M",
    "november": "N",
    "oscar": "O",
    "papa": "P",
    "peter": "P",
    "quebec": "Q",
    "queen": "Q",
    "romeo": "R",
    "sierra": "S",
    "tango": "T",
    "uniform": "U",
    "umbrella": "U",
    "victor": "V",
    "whiskey": "W",
    "xray": "X",
    "x-ray": "X",
    "yankee": "Y",
    "zulu": "Z",
    "zebra": "Z",
}

_DISFLUENCIES = frozenset(
    {"um", "uh", "uhh", "umm", "er", "err", "ah", "hmm", "hmmm", "like", "matlab", "actually", "basically", "literally"}
)
_TWO_WORD_DISFLUENCIES = frozenset({("you", "know"), ("i", "mean"), ("kind", "of"), ("sort", "of")})
_TOKEN_RE = re.compile(r"[A-Za-z0-9-]+|[^\w\s]")

# Patterns for redacting sensitive tokens in audit outputs (bounded quantifiers to prevent ReDoS)
_REDACT_LONG_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[\s\-]{0,3}){6,19}(?!\d)")
_REDACT_PAN_RE = re.compile(
    r"\b(?:[A-Z][\s\-]{0,2}){5}(?:\d[\s\-]{0,2}){4}[A-Z]\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Dual-view normalized utterance preserving lexical text and ASR-collapsed digit/code channel."""

    lexical: str
    compact_codes: str


def normalize_unicode(text: str) -> str:
    """Fold NFKC compatibility characters, strip invisible markers, and map homoglyphs."""
    if not text:
        return ""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPH_TABLE)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _is_digit_token(tok: str) -> str | None:
    if tok.isdigit():
        return tok
    return _SPOKEN_DIGITS.get(tok)


def collapse_asr_sequences(lexical: str) -> str:
    """Reconstruct spoken digits, multipliers, and phonetic spelled letters into compact tokens.

    Example:
        "my card is four double one um two three" -> "my card is 41123"
        "A for Apple B for Boy C for Cat P K 1 2 3 4 F" -> "ABCPK1234F"
    """
    if not lexical:
        return ""

    raw_tokens = _TOKEN_RE.findall(lexical)
    out: list[str] = []
    i = 0
    n = len(raw_tokens)

    while i < n:
        tok_raw = raw_tokens[i]
        tok = tok_raw.lower()

        # Skip punctuation separators inside digit/code streams
        if tok in {"-", "/", ",", "."} and out and out[-1].isalnum():
            i += 1
            continue

        # Handle "A for Apple" style spelling
        if (
            len(tok_raw) == 1
            and tok_raw.isalpha()
            and i + 2 < n
            and raw_tokens[i + 1].lower() in {"for", "as"}
            and raw_tokens[i + 2].lower() in _PHONETIC_LETTERS
        ):
            out.append(tok_raw.upper())
            i += 3
            continue

        # Handle NATO phonetic sequence (require >= 2 consecutive phonetic or code tokens to avoid normal English)
        if tok in _PHONETIC_LETTERS:
            prev_is_code = bool(out and len(out[-1]) == 1 and out[-1].isalnum())
            next_is_code = i + 1 < n and (
                raw_tokens[i + 1].lower() in _PHONETIC_LETTERS
                or raw_tokens[i + 1].lower() in _UNAMBIGUOUS_SPOKEN_DIGITS
                or (len(raw_tokens[i + 1]) == 1 and raw_tokens[i + 1].isalnum())
            )
            if prev_is_code or next_is_code:
                out.append(_PHONETIC_LETTERS[tok])
                i += 1
                continue

        # Handle "double four", "triple zero"
        if tok in _MULTIPLIERS and i + 1 < n:
            mult = _MULTIPLIERS[tok]
            nxt = raw_tokens[i + 1].lower()
            digit = nxt if (nxt.isdigit() and len(nxt) == 1) else _SPOKEN_DIGITS.get(nxt)
            if digit is not None:
                out.append(digit * mult)
                i += 2
                continue

        # Handle spoken digit runs (require neighbor digit context for ambiguous words like 'oh'/'no'/'do')
        if tok in _SPOKEN_DIGITS:
            is_ambiguous = tok not in _UNAMBIGUOUS_SPOKEN_DIGITS
            prev_digit = bool(out and out[-1].isdigit())
            next_digit = False
            if i + 1 < n:
                nxt_low = raw_tokens[i + 1].lower()
                next_digit = (
                    nxt_low.isdigit()
                    or nxt_low in _UNAMBIGUOUS_SPOKEN_DIGITS
                    or nxt_low in _MULTIPLIERS
                )
            if not is_ambiguous or prev_digit or next_digit:
                out.append(_SPOKEN_DIGITS[tok])
                i += 1
                continue

        # Strip 1-word or 2-word filler disfluencies (including consecutive fillers) inside code sequences
        def _filler_span_at(pos: int) -> int:
            if pos + 1 < n and (raw_tokens[pos].lower(), raw_tokens[pos + 1].lower()) in _TWO_WORD_DISFLUENCIES:
                return 2
            if pos < n and raw_tokens[pos].lower() in _DISFLUENCIES:
                return 1
            return 0

        span = _filler_span_at(i)
        if span > 0:
            prev_code = bool(out and out[-1].isalnum() and len(out[-1]) <= 4)
            # Advance across any consecutive fillers to inspect the next substantive token
            look = i + span
            while look < n:
                nxt_span = _filler_span_at(look)
                if nxt_span == 0:
                    break
                look += nxt_span
            next_code = look < n and (
                raw_tokens[look].isdigit()
                or raw_tokens[look].lower() in _UNAMBIGUOUS_SPOKEN_DIGITS
                or raw_tokens[look].lower() in _MULTIPLIERS
                or raw_tokens[look].lower() in _PHONETIC_LETTERS
                or (len(raw_tokens[look]) == 1 and raw_tokens[look].isalnum())
            )
            if prev_code and next_code:
                i = look
                continue

        out.append(tok_raw)
        i += 1

    # Merge adjacent single-letter or digit chunks that represent a spelled code
    merged: list[str] = []
    code_buf: list[str] = []

    def flush_buf() -> None:
        if not code_buf:
            return
        if len(code_buf) >= 2:
            merged.append("".join(code_buf))
        else:
            merged.extend(code_buf)
        code_buf.clear()

    def _is_code_atom(tok: str) -> bool:
        return tok.isdigit() or (len(tok) == 1 and tok.isalnum())

    n_out = len(out)
    for idx, token in enumerate(out):
        next_is_atom = idx + 1 < n_out and _is_code_atom(out[idx + 1])
        if token.isdigit():
            code_buf.append(token)
        elif len(token) == 1 and token.isalpha() and (code_buf or next_is_atom):
            code_buf.append(token.upper())
        else:
            flush_buf()
            merged.append(token)
    flush_buf()

    return " ".join(merged)


def normalize_utterance(text: str) -> NormalizedText:
    """Produce both cleaned lexical text and ASR-collapsed code representation."""
    lexical = normalize_unicode(text)
    compact = collapse_asr_sequences(lexical)
    return NormalizedText(lexical=lexical, compact_codes=compact)


def redact_sensitive_text(text: str, max_len: int = 180) -> str:
    """Mask PAN numbers and sensitive digit runs so raw PII/PCI/OTP never enters audit logs."""
    cleaned = normalize_unicode(text)

    def _mask_pan(match: re.Match[str]) -> str:
        compact = re.sub(r"[\s\-]+", "", match.group(0))
        return f"{compact[:2]}XXXXX{compact[-2:]}"

    masked = _REDACT_PAN_RE.sub(_mask_pan, cleaned)
    lowered = cleaned.lower()
    has_secret_ctx = any(k in lowered for k in ("otp", "pin", "cvv", "cvc", "passcode"))

    def _mask_digits(match: re.Match[str]) -> str:
        digits_only = re.sub(r"\D", "", match.group(0))
        if len(digits_only) <= 4:
            return "XXXX"
        if has_secret_ctx and len(digits_only) <= 8:
            return "[REDACTED-SECRET]"
        return f"{'X' * (len(digits_only) - 4)}{digits_only[-4:]}"

    masked = _REDACT_LONG_DIGITS_RE.sub(_mask_digits, masked)
    if len(masked) > max_len:
        return masked[: max_len - 3] + "..."
    return masked
