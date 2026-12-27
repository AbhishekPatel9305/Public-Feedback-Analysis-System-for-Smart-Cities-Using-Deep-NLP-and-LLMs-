"""Multilingual (English + Hinglish + Hindi/Devanagari) text preprocessing.

Preserves negation terms when needed for sentiment scoring while keeping
topic-modeling tokens clean and stopword-filtered.
"""

from __future__ import annotations

import re

# Devanagari block U+0900..U+097F is preserved so Hindi feedback is not stripped.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_NON_WORD_RE = re.compile(r"[^a-z0-9\u0900-\u097f'\s]")
_SPACE_RE = re.compile(r"\s+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "nothing",
        "neither",
        "nowhere",
        "hardly",
        "barely",
        "cannot",
        "can't",
        "cant",
        "won't",
        "wont",
        "don't",
        "dont",
        "didn't",
        "didnt",
        "doesn't",
        "doesnt",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
        "hasn't",
        "hasnt",
        "haven't",
        "havent",
        "nahi",
        "nahin",
        "nhi",
        "mat",
        "नहीं",
        "नही",
        "मत",
    }
)

HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "hai",
        "hain",
        "bahut",
        "bahot",
        "bohot",
        "nahi",
        "nahin",
        "nhi",
        "raha",
        "rahi",
        "rahe",
        "ho",
        "aur",
        "yahan",
        "wahan",
        "mein",
        "se",
        "ko",
        "ka",
        "ki",
        "ke",
        "paani",
        "pani",
        "bijli",
        "kachra",
        "sadak",
        "naali",
        "nali",
        "ganda",
        "gandi",
        "accha",
        "achha",
        "badhiya",
        "kharab",
        "toota",
        "tooti",
        "jaldi",
        "kripya",
        "pareshani",
        "dikkat",
        "shukriya",
        "dhanyawad",
    }
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "for", "from", "had", "has", "have", "in", "into", "is", "it", "its",
        "near", "of", "on", "or", "our", "out", "please", "so", "that", "the",
        "their", "there", "these", "they", "this", "those", "to", "too", "very",
        "was", "we", "were", "will", "with", "would", "area", "locality",
        # Hinglish filler words
        "hai", "hain", "ho", "aur", "ka", "ki", "ke", "ko", "mein", "me", "se",
        "par", "pe", "yahan", "wahan", "raha", "rahi", "rahe", "bahut", "bohot",
        "kuch", "bhi", "toh", "kripya", "abhi", "din", "liye",
    }
)


def normalize_text(text: str, *, keep_apostrophe: bool = True) -> str:
    """Lowercase and strip URLs, mentions, extra punctuation, and extra spaces."""
    raw = str(text or "").lower().strip()
    raw = _URL_RE.sub(" ", raw)
    raw = _MENTION_RE.sub(" ", raw)
    raw = _NON_WORD_RE.sub(" ", raw)
    if not keep_apostrophe:
        raw = raw.replace("'", "")
    return _SPACE_RE.sub(" ", raw).strip()


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize civic feedback while optionally preserving stopwords/negations."""
    norm = normalize_text(text, keep_apostrophe=True)
    tokens = [tok.strip("'") for tok in norm.split() if tok.strip("'")]
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok and tok not in STOPWORDS and tok not in NEGATION_WORDS]


def preprocess_text(text: str) -> str:
    """Return a clean stopword-filtered string suitable for TF-IDF and NMF."""
    return " ".join(tokenize(text, remove_stopwords=True))


def detect_language(text: str) -> str:
    """Classify feedback language roughly as Hindi, Hinglish, or English."""
    raw = str(text or "")
    if _DEVANAGARI_RE.search(raw):
        return "Hindi"
    tokens = set(normalize_text(raw, keep_apostrophe=False).split())
    hits = len(tokens & HINGLISH_MARKERS)
    if hits >= 2:
        return "Hinglish"
    if hits == 1 and len(tokens) <= 8:
        return "Hinglish"
    return "English"
