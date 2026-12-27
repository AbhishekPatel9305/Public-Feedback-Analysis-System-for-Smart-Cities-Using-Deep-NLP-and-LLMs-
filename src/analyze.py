"""Upgraded civic NLP engine: negation-aware sentiment, multilingual categorization,
urgency + SLA priority routing, NMF topic modeling, and duplicate clustering.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import (
    NEGATION_WORDS,
    detect_language,
    normalize_text,
    preprocess_text,
    tokenize,
)

# Multi-language (English + Hinglish + Hindi) phrase & keyword rules.
# Note: Standalone "street" is intentionally excluded from Electricity so
# drainage/sanitation complaints ("overflowing onto the street") are not misrouted.
CATEGORY_RULES: dict[str, dict[str, float]] = {
    "Sanitation": {
        "garbage": 1.6, "waste": 1.5, "trash": 1.5, "dumping": 1.6, "litter": 1.4,
        "drainage": 1.8, "drain": 1.6, "sewage": 2.0, "sewer": 1.9, "sweeping": 1.6,
        "sanitation": 1.8, "dirty": 1.0, "smell": 1.3, "odor": 1.3, "mosquito": 1.4,
        "dustbin": 1.6, "segregation": 1.6, "open drain": 2.2, "overflowing": 1.2,
        # Hinglish / Hindi
        "kachra": 2.0, "kooda": 2.0, "kuda": 1.9, "safai": 1.8, "naali": 2.0,
        "nali": 2.0, "ganda": 1.2, "gandagi": 1.9, "badbu": 1.7, "gutter": 1.9,
        "कचरा": 2.0, "सफाई": 1.8, "नाली": 2.0, "गंदगी": 1.9, "बदबू": 1.7,
    },
    "Roads": {
        "pothole": 2.0, "potholes": 2.0, "road": 1.4, "roads": 1.4, "highway": 1.5,
        "footpath": 1.6, "pavement": 1.5, "divider": 1.4, "asphalt": 1.6,
        "road repair": 2.2, "broken road": 2.2, "manhole": 1.9, "speed breaker": 1.9,
        "construction dust": 1.8, "dust pollution": 1.6, "waterlogging": 1.7,
        "dug up": 1.7, "uneven road": 1.9,
        # Hinglish / Hindi
        "sadak": 2.0, "gaddha": 2.1, "gaddhe": 2.1, "rasta": 1.4, "pul": 1.4,
        "सड़क": 2.0, "गड्ढा": 2.1, "गड्ढे": 2.1, "रास्ता": 1.5,
    },
    "Water Supply": {
        "water": 1.6, "water supply": 2.4, "drinking water": 2.3, "pipeline": 2.0,
        "pipe": 1.5, "leakage": 1.9, "tanker": 2.0, "tank": 1.3, "tanks": 1.3,
        "tap": 1.4, "low pressure": 1.9, "contaminated": 2.1, "muddy water": 2.2,
        "borewell": 1.9, "no water": 2.4,
        # Hinglish / Hindi
        "paani": 2.1, "pani": 2.1, "nal": 1.8, "tanki": 1.9, "ganda paani": 2.4,
        "पानी": 2.1, "नल": 1.8, "टंकी": 1.9, "लीकेज": 2.0,
    },
    "Electricity": {
        "electricity": 2.0, "power cut": 2.3, "power cuts": 2.3, "blackout": 2.1,
        "outage": 2.0, "voltage": 2.0, "transformer": 2.2, "live wire": 2.6,
        "electric pole": 2.2, "electric shock": 2.6, "street light": 2.4,
        "street lights": 2.4, "streetlight": 2.4, "streetlights": 2.4,
        "lamp post": 2.1, "dark road": 1.8, "short circuit": 2.4,
        # Hinglish / Hindi
        "bijli": 2.2, "batti": 1.8, "light": 1.1, "lights": 1.1, "taar": 1.6,
        "बिजली": 2.2, "लाइट": 1.6, "अंधेरा": 1.6, "तार": 1.6,
    },
    "Traffic": {
        "traffic": 2.0, "traffic jam": 2.4, "signal": 1.9, "signals": 1.9,
        "parking": 1.8, "illegal parking": 2.2, "wrong side": 2.0, "congestion": 2.0,
        "bus": 1.5, "bus stop": 2.1, "metro": 1.5, "auto": 1.2, "vehicles": 1.3,
        "zebra crossing": 2.0, "junction": 1.6, "overspeeding": 2.0,
        "rash driving": 2.1, "encroachment": 1.7,
        # Hinglish / Hindi
        "jaam": 2.1, "jam": 1.9, "bheed": 1.4, "gaadi": 1.4, "red light": 2.0,
        "ट्रैफिक": 2.1, "जाम": 2.1, "पार्किंग": 1.9, "सिग्नल": 2.0,
    },
    "Public Safety": {
        "unsafe": 1.9, "safety": 1.8, "women safety": 2.6, "cctv": 2.1,
        "stray dog": 2.3, "stray dogs": 2.3, "harassment": 2.4, "theft": 2.2,
        "robbery": 2.3, "crime": 2.2, "police": 1.8, "patrol": 1.9, "scared": 1.6,
        "eve teasing": 2.5, "fire hazard": 2.4, "accident": 1.6, "accidents": 1.6,
        "open manhole": 2.0, "stray cattle": 2.1,
        # Hinglish / Hindi
        "chori": 2.1, "khatra": 2.0, "dar": 1.6, "suraksha": 2.0, "kutta": 1.8,
        "kutte": 1.9, "surakshit": 1.9, "aag": 2.1, "हादसा": 2.0,
        "सुरक्षा": 2.0, "खतरा": 2.0, "चोरी": 2.1, "कुत्ते": 1.9,
    },
    "Governance": {
        "portal": 2.0, "grievance": 2.0, "complaint status": 2.4, "officer": 1.8,
        "no officer": 2.3, "responds": 1.6, "response": 1.5, "bribe": 2.5,
        "corruption": 2.5, "website": 1.8, "app": 1.3, "helpline": 1.9,
        "certificate": 1.8, "property tax": 2.1, "slow": 1.2, "delay": 1.7,
        "delayed": 1.7, "pending": 1.8, "unresponsive": 2.1, "closed without": 2.4,
        "municipal": 1.3, "staff": 1.2, "dashboard": 1.6,
        # Hinglish / Hindi
        "shikayat": 2.2, "rishwat": 2.6, "sunwai": 2.2, "adhikari": 2.1,
        "status": 1.5, "karwai": 2.0, "शिकायत": 2.2, "रिश्वत": 2.6, "अधिकारी": 2.1,
    },
    "Parks & Public Spaces": {
        "park": 2.1, "parks": 2.1, "garden": 2.0, "benches": 2.0, "bench": 1.9,
        "playground": 2.2, "green space": 2.3, "plants": 1.8, "trees": 1.7,
        "tree": 1.6, "swing": 1.8, "jogging track": 2.2, "public toilet": 2.0,
        "fountain": 1.8, "footover": 1.6, "community hall": 2.0, "loud noise": 1.5,
        "noise pollution": 1.8, "construction noise": 1.7,
        # Hinglish / Hindi
        "bagicha": 2.1, "ped": 1.8, "jhoole": 2.0, "paudhe": 1.9, "शोर": 1.7,
        "पार्क": 2.1, "पेड़": 1.8, "पौधे": 1.9,
    },
}

DEPARTMENT_ROUTING: dict[str, str] = {
    "Sanitation": "Solid Waste & Sanitation Dept",
    "Roads": "Public Works Dept (PWD)",
    "Water Supply": "Municipal Water Board",
    "Electricity": "Power & Street Lighting Dept",
    "Traffic": "Traffic Police & Mobility Cell",
    "Public Safety": "Safety & Enforcement Wing",
    "Governance": "Citizen Grievance Cell (e-Gov)",
    "Parks & Public Spaces": "Horticulture & Parks Dept",
    "Other": "General Municipal Helpdesk",
}

POSITIVE_LEXICON: dict[str, float] = {
    "appreciate": 1.6, "appreciated": 1.6, "thanks": 1.4, "thank": 1.4,
    "grateful": 1.6, "cleaner": 1.5, "clean": 1.3, "improved": 1.6,
    "improvement": 1.5, "good": 1.2, "great": 1.5, "excellent": 1.8,
    "awesome": 1.7, "safely": 1.4, "safe": 1.3, "smooth": 1.3, "fast": 1.3,
    "quick": 1.3, "resolved": 1.7, "fixed": 1.5, "helpful": 1.5, "happy": 1.5,
    "well": 0.9, "kudos": 1.7, "efficient": 1.5, "neat": 1.3, "green": 0.8,
    "nice": 1.2, "prompt": 1.5, "working": 1.0,
    # Hinglish / Hindi
    "accha": 1.4, "achha": 1.4, "acha": 1.3, "badhiya": 1.6, "shandaar": 1.7,
    "saaf": 1.5, "sudhar": 1.6, "shukriya": 1.6, "dhanyawad": 1.6,
    "behtar": 1.5, "surakshit": 1.4, "अच्छा": 1.4, "बढ़िया": 1.6,
    "साफ": 1.5, "सुधार": 1.6, "धन्यवाद": 1.6, "शुक्रिया": 1.6,
}

NEGATIVE_LEXICON: dict[str, float] = {
    "unbearable": 2.0, "unsafe": 1.9, "struggling": 1.6, "huge": 1.0,
    "broken": 1.7, "dirty": 1.6, "blocked": 1.6, "faulty": 1.7, "serious": 1.4,
    "slow": 1.3, "emergency": 2.0, "dangerously": 2.0, "dangerous": 1.9,
    "overflowing": 1.8, "overflow": 1.7, "frequent": 1.0, "disturbing": 1.5,
    "scared": 1.7, "terrible": 1.9, "worst": 2.0, "pathetic": 2.0, "bad": 1.5,
    "poor": 1.5, "poorly": 1.5, "inaccurate": 1.4, "confused": 1.2, "dry": 1.1,
    "incomplete": 1.4, "pollution": 1.4, "smell": 1.4, "stink": 1.6,
    "leakage": 1.5, "contaminated": 1.9, "bribe": 2.2, "corruption": 2.2,
    "pending": 1.3, "delayed": 1.4, "delay": 1.3, "jam": 1.4, "jams": 1.4,
    "accident": 1.8, "accidents": 1.8, "harassment": 2.1, "theft": 2.0,
    "damaged": 1.6, "outage": 1.7, "blackout": 1.8, "dark": 1.1, "stuck": 1.2,
    "waterlogging": 1.6, "muddy": 1.4, "loud": 1.2, "ignored": 1.7,
    "unresponsive": 1.8, "mosquito": 1.4, "mosquitoes": 1.5, "risk": 1.4,
    "flooded": 1.9, "hazard": 1.9, "hazardous": 2.0,
    # Hinglish / Hindi
    "ganda": 1.6, "gandi": 1.6, "gandagi": 1.8, "kharab": 1.7, "toota": 1.7,
    "tooti": 1.7, "band": 1.4, "badbu": 1.7, "pareshani": 1.7, "dikkat": 1.5,
    "khatra": 1.9, "khatarnak": 2.0, "dar": 1.6, "jaam": 1.6, "rishwat": 2.2,
    "chori": 2.0, "bekar": 1.8, "bura": 1.6, "laapata": 1.5, "laparwah": 1.8,
    "गंदा": 1.6, "गंदगी": 1.8, "खराब": 1.7, "टूटा": 1.7, "बंद": 1.4,
    "बदबू": 1.7, "परेशानी": 1.7, "दिक्कत": 1.5, "खतरा": 1.9, "रिश्वत": 2.2,
}

# Negated phrases that should always be strongly negative regardless of stem weights.
CRITICAL_NEGATION_PHRASES: dict[str, float] = {
    "not working": 1.6,
    "never updated": 1.5,
    "not collected": 1.6,
    "no officer responds": 1.9,
    "no water": 2.0,
    "cannot play safely": 1.8,
    "no response": 1.7,
    "closed without resolving": 2.0,
    "nahi aa raha": 1.7,
    "nahi aa rahi": 1.7,
    "kaam nahi": 1.7,
    "sunwai nahi": 1.8,
    "safai nahi": 1.7,
}

HIGH_URGENCY_KEYWORDS: dict[str, float] = {
    "emergency": 2.2, "immediate": 1.6, "urgent": 1.6, "urgently": 1.6,
    "unsafe": 1.5, "accident": 1.8, "accidents": 1.8, "serious": 1.3,
    "overflowing": 1.5, "overflow": 1.4, "dangerously": 1.8, "dangerous": 1.7,
    "live wire": 2.5, "electric shock": 2.6, "open manhole": 2.4, "fire": 2.4,
    "gas leak": 2.5, "contaminated": 2.0, "flooded": 1.9, "short circuit": 2.2,
    "harassment": 2.2, "theft": 1.8, "robbery": 2.2, "bribe": 1.9,
    "hospital": 1.2, "school": 1.1, "children": 1.1, "women safety": 2.0,
    "elderly": 1.0, "ambulance": 1.8, "faulty": 1.2, "collapsed": 2.3,
    "pipeline leakage": 1.4, "water leakage": 1.4, "leakage": 1.0, "sewage": 1.4,
    "blocked": 1.0, "unbearable": 1.2, "paani nahi": 1.5, "पानी नहीं": 1.5,
    "khatra": 1.7, "khatarnak": 1.9, "aag": 2.2, "jaldi": 1.2, "turant": 1.5,
    "खतरा": 1.8, "तुरंत": 1.5, "आग": 2.2, "हादसा": 2.0,
}

SLA_TIERS: dict[int, tuple[str, str]] = {
    5: ("P1 · Critical", "4–12 hours"),
    4: ("P2 · High", "24 hours"),
    3: ("P3 · Medium", "72 hours"),
    2: ("P4 · Routine", "7 days"),
    1: ("P4 · Low", "7 days"),
}


def infer_category_with_signals(text: str) -> tuple[str, list[str], float]:
    """Assign the best civic category plus matched keywords and confidence score."""
    norm = f" {normalize_text(text, keep_apostrophe=False)} "
    token_set = set(norm.split())
    best_cat = "Other"
    best_score = 0.0
    total_score = 0.0
    best_hits: list[str] = []

    for category, rules in CATEGORY_RULES.items():
        score = 0.0
        hits: list[str] = []
        for phrase, weight in rules.items():
            matched = (
                f" {phrase} " in norm
                if " " in phrase
                else phrase in token_set
            )
            if matched:
                score += weight
                hits.append(phrase)
        total_score += score
        if score > best_score:
            best_score = score
            best_cat = category
            best_hits = hits

    if best_score <= 0:
        return "Other", [], 0.0

    confidence = round(min(0.99, best_score / max(total_score, 1e-9)), 2)
    return best_cat, best_hits[:4], confidence


def infer_category(text: str) -> str:
    """Return the primary civic service category for a feedback entry."""
    category, _, _ = infer_category_with_signals(text)
    return category


def analyze_sentiment(text: str) -> tuple[float, str, list[str]]:
    """Compute negation-aware normalized sentiment score in ``[-1, 1]``.

    Checks a 3-token lookback window for English/Hinglish/Hindi negation words
    so phrases like ``"cannot play safely"`` flip to negative instead of positive.
    """
    tokens = tokenize(text, remove_stopwords=False)
    norm = normalize_text(text, keep_apostrophe=False)

    raw_score = 0.0
    magnitude = 0.0
    signals: list[str] = []

    for phrase, penalty in CRITICAL_NEGATION_PHRASES.items():
        if phrase in norm:
            raw_score -= penalty
            magnitude += penalty
            signals.append(f'"{phrase}" (-)')

    for idx, tok in enumerate(tokens):
        window_start = max(0, idx - 3)
        negated = any(t in NEGATION_WORDS for t in tokens[window_start:idx])

        if tok in POSITIVE_LEXICON:
            weight = POSITIVE_LEXICON[tok]
            if negated:
                raw_score -= weight * 1.15
                signals.append(f"not {tok} (-)")
            else:
                raw_score += weight
                signals.append(f"{tok} (+)")
            magnitude += weight
        elif tok in NEGATIVE_LEXICON:
            weight = NEGATIVE_LEXICON[tok]
            # Avoid double-counting "no water" or flipping "no officer responds" incorrectly
            if negated:
                raw_score += weight * 0.5
                signals.append(f"not {tok} (+)")
            else:
                raw_score -= weight
                signals.append(f"{tok} (-)")
            magnitude += weight

    if magnitude == 0:
        return 0.0, "Neutral", []

    normalized = float(np.clip(raw_score / max(magnitude, 2.0), -1.0, 1.0))
    if normalized >= 0.15:
        label = "Positive"
    elif normalized <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"
    return round(normalized, 3), label, signals[:5]


def sentiment_score(text: str) -> float:
    score, _, _ = analyze_sentiment(text)
    return score


def sentiment_label(score: float) -> str:
    if score >= 0.15:
        return "Positive"
    if score <= -0.15:
        return "Negative"
    return "Neutral"


def compute_urgency(text: str, sentiment_val: float = 0.0) -> tuple[int, list[str]]:
    """Estimate urgency on a 1–5 integer scale with matched hazard signals."""
    norm = f" {normalize_text(text, keep_apostrophe=False)} "
    token_set = set(norm.split())
    raw = 1.0
    hits: list[str] = []

    for phrase, weight in HIGH_URGENCY_KEYWORDS.items():
        matched = (
            f" {phrase} " in norm
            if " " in phrase
            else phrase in token_set
        )
        if matched:
            raw += weight
            hits.append(phrase)

    for phrase in CRITICAL_NEGATION_PHRASES:
        if phrase in norm:
            raw += 0.9
            hits.append(phrase)

    # Strong positive praise should never stay above urgency 1
    if sentiment_val >= 0.35 and not hits:
        return 1, []
    if sentiment_val <= -0.45:
        raw += 0.6

    urgency = int(np.clip(round(raw), 1, 5))
    return urgency, hits[:4]


def urgency_score(text: str) -> int:
    sent, _, _ = analyze_sentiment(text)
    u, _ = compute_urgency(text, sent)
    return u


def route_department(category: str) -> str:
    return DEPARTMENT_ROUTING.get(category, "General Municipal Helpdesk")


def sla_priority(urgency: int) -> tuple[str, str]:
    return SLA_TIERS.get(int(np.clip(urgency, 1, 5)), ("P4 · Routine", "7 days"))


def extract_topics(texts: list[str], n_topics: int = 5) -> list[str]:
    """Return lightweight topic labels inferred from TF-IDF + NMF components."""
    cleaned = [preprocess_text(text) for text in texts]
    non_empty_indices = [i for i, txt in enumerate(cleaned) if txt]
    if len(non_empty_indices) < 5:
        return ["general civic feedback"] * len(texts)

    valid_texts = [cleaned[i] for i in non_empty_indices]
    vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(valid_texts)
    if matrix.shape[1] < 2:
        return ["general civic feedback"] * len(texts)

    topic_count = max(2, min(n_topics, matrix.shape[0] - 1, matrix.shape[1] - 1))
    model = NMF(n_components=topic_count, random_state=42, init="nndsvda", max_iter=350)
    topic_matrix = model.fit_transform(matrix)
    feature_names = vectorizer.get_feature_names_out()

    topic_names: list[str] = []
    for component in model.components_:
        top_terms = [feature_names[idx] for idx in component.argsort()[-3:]][::-1]
        topic_names.append(", ".join(top_terms))

    full_topics = ["general civic feedback"] * len(texts)
    for pos, orig_idx in enumerate(non_empty_indices):
        full_topics[orig_idx] = topic_names[int(topic_matrix[pos].argmax())]
    return full_topics


def detect_duplicate_clusters(
    df: pd.DataFrame,
    similarity_threshold: float = 0.48,
) -> pd.Series:
    """Group near-duplicate complaints using TF-IDF cosine similarity.

    Returns a cluster ID (e.g. ``DUP-01``) for rows belonging to a recurring
    cluster of size >= 2, or ``""`` for unique complaints.
    """
    if len(df) < 2:
        return pd.Series([""] * len(df), index=df.index)

    cleaned = [preprocess_text(t) for t in df["feedback_text"].astype(str)]
    if sum(bool(x) for x in cleaned) < 2:
        return pd.Series([""] * len(df), index=df.index)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    mat = vec.fit_transform(cleaned)
    sim = cosine_similarity(mat)

    n = len(df)
    visited = [False] * n
    labels = [""] * n
    cluster_num = 0

    for i in range(n):
        if visited[i] or not cleaned[i]:
            continue
        group = [i]
        visited[i] = True
        for j in range(i + 1, n):
            if not visited[j] and cleaned[j] and sim[i, j] >= similarity_threshold:
                if "category" not in df.columns or df["category"].iloc[i] == df["category"].iloc[j]:
                    group.append(j)
                    visited[j] = True
        if len(group) >= 2:
            cluster_num += 1
            cid = f"DUP-{cluster_num:02d}"
            for idx in group:
                labels[idx] = cid

    return pd.Series(labels, index=df.index)


def analyze_single_feedback(text: str) -> dict[str, Any]:
    """Run the full NLP & routing pipeline on one citizen complaint/suggestion."""
    language = detect_language(text)
    category, cat_hits, cat_conf = infer_category_with_signals(text)
    sent_val, sent_lbl, sent_hits = analyze_sentiment(text)
    urgency, urg_hits = compute_urgency(text, sent_val)
    department = route_department(category)
    priority_label, sla_window = sla_priority(urgency)

    return {
        "feedback_text": text,
        "clean_text": preprocess_text(text),
        "language": language,
        "category": category,
        "category_confidence": cat_conf,
        "category_signals": cat_hits,
        "department": department,
        "sentiment_score": sent_val,
        "sentiment": sent_lbl,
        "sentiment_signals": sent_hits,
        "urgency": urgency,
        "urgency_signals": urg_hits,
        "priority": priority_label,
        "sla_target": sla_window,
    }


def analyze_feedback(dataframe: pd.DataFrame, *, n_topics: int = 5) -> pd.DataFrame:
    """Run the complete civic NLP pipeline on a dataframe of feedback entries."""
    if "feedback_text" not in dataframe.columns:
        raise ValueError("Input CSV must contain a 'feedback_text' column.")

    df = dataframe.copy()
    if "feedback_id" not in df.columns:
        df["feedback_id"] = np.arange(1, len(df) + 1)
    if "ward" not in df.columns:
        df["ward"] = "Unspecified"
    if "source" not in df.columns:
        df["source"] = "Unknown"

    texts = df["feedback_text"].fillna("").astype(str).tolist()
    results = [analyze_single_feedback(t) for t in texts]

    df["clean_text"] = [r["clean_text"] for r in results]
    df["language"] = [r["language"] for r in results]
    df["category"] = [r["category"] for r in results]
    df["category_confidence"] = [r["category_confidence"] for r in results]
    df["department"] = [r["department"] for r in results]
    df["sentiment_score"] = [r["sentiment_score"] for r in results]
    df["sentiment"] = [r["sentiment"] for r in results]
    df["urgency"] = [r["urgency"] for r in results]
    df["priority"] = [r["priority"] for r in results]
    df["sla_target"] = [r["sla_target"] for r in results]
    df["topic"] = extract_topics(texts, n_topics=n_topics)
    df["duplicate_cluster"] = detect_duplicate_clusters(df)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    return df


def summarize_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Build aggregate KPIs, ward hotspots, department load, and SLA alerts."""
    total = int(len(df))
    if total == 0:
        return {
            "total_feedback": 0,
            "most_common_category": "N/A",
            "negative_feedback_count": 0,
            "positive_feedback_count": 0,
            "neutral_feedback_count": 0,
            "critical_count": 0,
            "high_priority_count": 0,
            "duplicate_issue_count": 0,
            "average_urgency": 0.0,
            "average_sentiment": 0.0,
            "top_urgent_issues": df,
            "ward_breakdown": pd.DataFrame(),
            "ward_hotspots": pd.DataFrame(),
            "department_workload": pd.DataFrame(),
        }

    most_common_category = Counter(df["category"]).most_common(1)[0][0]
    urgent_cols = [
        c for c in ["feedback_id", "ward", "category", "department", "priority", "urgency", "sla_target", "feedback_text"]
        if c in df.columns
    ]
    highest_urgency = df.sort_values(["urgency", "sentiment_score"], ascending=[False, True]).head(10)[urgent_cols]

    ward_breakdown = (
        df.groupby(["ward", "category"])
        .size()
        .reset_index(name="count")
        .sort_values(["ward", "count"], ascending=[True, False])
    )

    ward_hotspots = (
        df.groupby("ward")
        .agg(
            complaints=("feedback_id", "count"),
            avg_urgency=("urgency", "mean"),
            negative_pct=("sentiment", lambda s: round(float((s == "Negative").mean() * 100), 1)),
            critical_p1=("urgency", lambda s: int((s >= 5).sum())),
            top_category=("category", lambda s: Counter(s).most_common(1)[0][0]),
        )
        .reset_index()
        .sort_values(["critical_p1", "avg_urgency", "complaints"], ascending=[False, False, False])
    )
    ward_hotspots["avg_urgency"] = ward_hotspots["avg_urgency"].round(2)

    department_workload = (
        df.groupby("department")
        .agg(
            total=("feedback_id", "count"),
            p1_critical=("urgency", lambda s: int((s >= 5).sum())),
            p2_high=("urgency", lambda s: int((s == 4).sum())),
            avg_urgency=("urgency", "mean"),
        )
        .reset_index()
        .sort_values(["p1_critical", "total"], ascending=[False, False])
    )
    department_workload["avg_urgency"] = department_workload["avg_urgency"].round(2)

    return {
        "total_feedback": total,
        "most_common_category": most_common_category,
        "negative_feedback_count": int((df["sentiment"] == "Negative").sum()),
        "positive_feedback_count": int((df["sentiment"] == "Positive").sum()),
        "neutral_feedback_count": int((df["sentiment"] == "Neutral").sum()),
        "critical_count": int((df["urgency"] >= 5).sum()),
        "high_priority_count": int((df["urgency"] >= 4).sum()),
        "duplicate_issue_count": int((df["duplicate_cluster"].fillna("") != "").sum()) if "duplicate_cluster" in df.columns else 0,
        "average_urgency": round(float(df["urgency"].mean()), 2),
        "average_sentiment": round(float(df["sentiment_score"].mean()), 3),
        "top_urgent_issues": highest_urgency,
        "ward_breakdown": ward_breakdown,
        "ward_hotspots": ward_hotspots,
        "department_workload": department_workload,
    }
