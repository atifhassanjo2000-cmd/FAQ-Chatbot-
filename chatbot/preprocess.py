"""Text preprocessing with NLTK: normalise -> tokenise -> remove stop-words -> lemmatise.

Everything degrades gracefully: if NLTK corpora cannot be downloaded (offline),
we fall back to scikit-learn's stop-word list and a Porter stemmer, so the bot
always runs.
"""
from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# NLTK tokenizer that needs no external data files
_TOKENIZER = RegexpTokenizer(r"[a-z0-9]+")

# Negations change meaning ("can I cancel" vs "I can not cancel") so we keep them.
_KEEP = {"no", "not", "nor", "cannot"}


def _ensure(resource: str, path: str) -> bool:
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
            nltk.data.find(path)
            return True
        except Exception:
            return False


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    if _ensure("stopwords", "corpora/stopwords"):
        from nltk.corpus import stopwords

        words = set(stopwords.words("english"))
    else:
        words = set(ENGLISH_STOP_WORDS)
    return frozenset(words - _KEEP)


@lru_cache(maxsize=1)
def _lemmatizer():
    if _ensure("wordnet", "corpora/wordnet"):
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
            # noun pass then verb pass: "shipping" -> "ship", "orders" -> "order"
            return lambda w: lem.lemmatize(lem.lemmatize(w), pos="v")
        except LookupError:
            pass
    return PorterStemmer().stem


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'(s|re|ve|ll|d|m)\b", "", text)
    return text


def preprocess(text: str) -> str:
    """Return a normalised string of lemmas, ready for TF-IDF."""
    stop, lemma = _stopwords(), _lemmatizer()
    tokens = _TOKENIZER.tokenize(clean_text(text))
    return " ".join(lemma(t) for t in tokens if t not in stop and len(t) > 1)
