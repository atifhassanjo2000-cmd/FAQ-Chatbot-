from pathlib import Path

import pytest

from chatbot.engine import FAQEngine
from chatbot.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bot():
    return FAQEngine(ROOT / "data" / "faqs.json")


def test_preprocess_removes_stopwords_and_lemmatises():
    out = preprocess("How can I track my orders?")
    assert "track" in out and "order" in out and "how" not in out.split()


@pytest.mark.parametrize("query,expected", [
    ("how do i track my order", "track my order"),
    ("where is my package", "track my order"),
    ("what's your refund time", "refunds take"),
    ("can i cancel", "cancel my order"),
    ("forgot my pasword", "forgot my password"),          # typo
    ("do you accept paypal", "payment methods"),
    ("shipping cost", "shipping cost"),
])
def test_matches_expected_faq(bot, query, expected):
    r = bot.ask(query)
    assert r.status in {"answer", "clarify"}
    assert expected in r.match.question.lower()


def test_unrelated_question_falls_back(bot):
    assert bot.ask("who won the football world cup").status == "fallback"


def test_small_talk_and_empty(bot):
    assert bot.ask("hello").status == "smalltalk"
    assert bot.ask("   ").status == "fallback"
