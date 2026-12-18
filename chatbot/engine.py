"""FAQ matching engine: hybrid TF-IDF (word + character n-grams) + cosine similarity."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import clean_text, preprocess

SMALL_TALK = [
    (re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|salam|assalam.*)\W*$", re.I),
     "Hello! 👋 I'm the ShopEasy assistant. Ask me about orders, shipping, returns, payments or your account."),
    (re.compile(r"^\s*(thanks|thank you|thx|shukriya|ok thanks)\W*$", re.I),
     "You're welcome! Anything else I can help with?"),
    (re.compile(r"^\s*(bye|goodbye|see you|exit|quit)\W*$", re.I),
     "Goodbye! Have a great day 🙂"),
]

FALLBACK = ("Sorry, I couldn't find a good answer to that. Try rephrasing, or contact "
            "support@shopeasy.example and a human will help you.")


@dataclass
class Match:
    faq_id: int
    category: str
    question: str
    answer: str
    score: float


@dataclass
class Response:
    answer: str
    status: str                       # answer | clarify | fallback | smalltalk
    confidence: float = 0.0
    match: Match | None = None
    suggestions: list[Match] = field(default_factory=list)


class FAQEngine:
    def __init__(self, faq_path: str | Path, answer_threshold: float = 0.45,
                 clarify_threshold: float = 0.22, word_weight: float = 0.6,
                 log_path: str | Path | None = None):
        self.answer_threshold = answer_threshold
        self.clarify_threshold = clarify_threshold
        self.word_weight = word_weight
        self.log_path = Path(log_path) if log_path else None
        self.faqs = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self._build()

    # ---------- indexing ----------
    def _build(self) -> None:
        self._row_faq: list[int] = []
        raw: list[str] = []
        for i, faq in enumerate(self.faqs):
            for text in [faq["question"], *faq.get("variants", [])]:
                self._row_faq.append(i)
                raw.append(text)
        self._row_faq_arr = np.array(self._row_faq)

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.Xw = self.word_vec.fit_transform([preprocess(t) for t in raw])
        self.Xc = self.char_vec.fit_transform([clean_text(t) for t in raw])  # typo tolerant

    # ---------- matching ----------
    def _scores(self, query: str) -> np.ndarray:
        qw = self.word_vec.transform([preprocess(query)])
        qc = self.char_vec.transform([clean_text(query)])
        sims = (self.word_weight * cosine_similarity(qw, self.Xw)[0]
                + (1 - self.word_weight) * cosine_similarity(qc, self.Xc)[0])
        best = np.zeros(len(self.faqs))
        np.maximum.at(best, self._row_faq_arr, sims)   # best-matching phrasing per FAQ
        return best

    def _match(self, idx: int, score: float) -> Match:
        f = self.faqs[idx]
        return Match(idx, f.get("category", "General"), f["question"], f["answer"], float(score))

    def top_matches(self, query: str, k: int = 3) -> list[Match]:
        scores = self._scores(query)
        return [self._match(i, scores[i]) for i in np.argsort(scores)[::-1][:k]]

    def ask(self, query: str, top_k: int = 3) -> Response:
        query = (query or "").strip()
        if not query:
            return Response("Please type a question.", "fallback")
        for pattern, reply in SMALL_TALK:
            if pattern.match(query):
                return Response(reply, "smalltalk", 1.0)
        if not preprocess(query):
            return self._fallback(query)

        matches = self.top_matches(query, top_k)
        best = matches[0]
        if best.score >= self.answer_threshold:
            return Response(best.answer, "answer", best.score, best, matches[1:])
        if best.score >= self.clarify_threshold:
            return Response("I'm not completely sure. Did you mean one of these?",
                            "clarify", best.score, best, matches)
        return self._fallback(query, best.score)

    def _fallback(self, query: str, score: float = 0.0) -> Response:
        self._log_unanswered(query, score)
        return Response(FALLBACK, "fallback", score)

    # ---------- analytics ----------
    def _log_unanswered(self, query: str, score: float) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["timestamp", "query", "best_score"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), query, f"{score:.3f}"])

    @property
    def categories(self) -> list[str]:
        return sorted({f.get("category", "General") for f in self.faqs})
