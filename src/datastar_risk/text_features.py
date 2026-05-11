from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, List
from urllib.parse import urlparse

import pandas as pd


URL_PATTERN = (
    r"(?:https?://|www\.|[A-Za-z0-9.-]+\."
    r"(?:com|net|org|io|ai|co|edu|gov|me|ly|ee|xyz|site|online|top|link|app|dev|finance|biz|info|shop|live|click|ru|uk|tr|de|fr|es|it|br|in|jp|cn|kr|au|ca))"
)
TOKEN_RE = re.compile(r"[\w$#@']+", re.UNICODE)
WORD_RE = re.compile(r"[\w']+", re.UNICODE)
TURKISH_CHAR_MAP = str.maketrans(
    {
        "\u0131": "i",
        "\u0130": "i",
        "\u011f": "g",
        "\u011e": "g",
        "\u00fc": "u",
        "\u00dc": "u",
        "\u015f": "s",
        "\u015e": "s",
        "\u00f6": "o",
        "\u00d6": "o",
        "\u00e7": "c",
        "\u00c7": "c",
    }
)

STOPWORDS = {
    "the",
    "and",
    "for",
    "you",
    "are",
    "that",
    "this",
    "with",
    "from",
    "have",
    "has",
    "will",
    "your",
    "our",
    "was",
    "were",
    "but",
    "not",
    "can",
    "all",
    "bir",
    "ve",
    "bu",
    "da",
    "de",
    "ile",
    "icin",
    "cok",
}

GENERIC_SIGNATURE_TERMS = {
    "yes",
    "lol",
    "nice",
    "good",
    "love",
    "thank",
    "thanks",
    "birthday",
    "happy",
    "happy birthday",
    "sorry",
    "i'm sorry",
    "i'm",
    "awesome",
}

MEDIA_SIGNATURE_TERMS = {
    "jpeg",
    "jpg",
    "png",
    "gif",
    "preview",
    "redd",
    "pjpg",
    "image",
    "photo",
}

WEAK_SIGNATURE_TERMS = GENERIC_SIGNATURE_TERMS | MEDIA_SIGNATURE_TERMS


def _clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


def normalize_column_name(value: Any) -> str:
    normalized = fold_text_for_match(value)
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    return re.sub(r"_+", "_", normalized).strip("_")


def fold_text_for_match(value: Any) -> str:
    text = _clean_scalar(value).casefold().translate(TURKISH_CHAR_MAP)
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def unicode_text_for_match(value: Any) -> str:
    text = _clean_scalar(value).casefold().translate(TURKISH_CHAR_MAP)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def _pattern_count(text: str, patterns: List[str], extra_text: Any = None) -> int:
    haystacks = [text]
    if extra_text and extra_text != text:
        haystacks.append(extra_text)
    return sum(
        1
        for pattern in patterns
        if any(re.search(pattern, haystack, flags=re.IGNORECASE) for haystack in haystacks if haystack)
    )


def normalize_text(text: Any) -> str:
    value = fold_text_for_match(text)
    value = re.sub(URL_PATTERN, " ", value, flags=re.IGNORECASE)
    value = re.sub(r"[@#]\w+", " ", value)
    value = re.sub(r"[^\w']+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def extract_domain(value: Any) -> str:
    raw = _clean_scalar(value).lower()
    if not raw:
        return "unknown"
    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    domain = parsed.netloc or parsed.path.split("/")[0]
    domain = domain.replace("www.", "").strip(".")
    return domain or "unknown"


def keyword_signature(value: Any, max_terms: int = 8) -> str:
    raw = fold_text_for_match(value)
    if not raw:
        return ""
    terms: List[str] = []
    for part in re.split(r"[,;|/\n\t]+", raw):
        cleaned = re.sub(r"[^\w$#@' ]+", " ", part, flags=re.UNICODE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) >= 3 and cleaned not in STOPWORDS:
            terms.append(cleaned)
    if not terms:
        return ""
    counter = Counter(terms)
    top_terms = [term for term, _ in counter.most_common(max_terms)]
    return "|".join(sorted(set(top_terms)))


def signature_terms(signature: Any) -> List[str]:
    raw = _clean_scalar(signature).lower()
    if not raw:
        return []
    payload = raw.split(":", 1)[-1]
    return [term.strip() for term in payload.split("|") if term.strip()]


def is_weak_narrative_signature(signature: Any) -> bool:
    terms = signature_terms(signature)
    if not terms:
        return True
    return all(term in WEAK_SIGNATURE_TERMS for term in terms)


def text_signature(text: Any, max_terms: int = 10) -> str:
    normalized = normalize_text(text)
    if not normalized:
        return ""
    tokens = [
        token
        for token in WORD_RE.findall(normalized)
        if len(token) >= 3 and token not in STOPWORDS
    ]
    if not tokens:
        return ""
    counter = Counter(tokens)
    top_tokens = [token for token, _ in counter.most_common(max_terms)]
    return "|".join(sorted(set(top_tokens)))


def narrative_signature(text: Any, keywords: Any = None) -> str:
    kw_sig = keyword_signature(keywords)
    if kw_sig:
        return f"kw:{kw_sig}"
    txt_sig = text_signature(text)
    return f"tx:{txt_sig}" if txt_sig else ""
