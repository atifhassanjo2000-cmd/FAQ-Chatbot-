"""Terminal version of the chatbot:  python cli.py"""
from pathlib import Path

from chatbot.engine import FAQEngine

ROOT = Path(__file__).parent


def main() -> None:
    bot = FAQEngine(ROOT / "data" / "faqs.json", log_path=ROOT / "logs" / "unanswered.csv")
    print("ShopEasy FAQ Bot (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        r = bot.ask(q)
        print(f"Bot: {r.answer}  [{r.status}, confidence {r.confidence:.2f}]")
        if r.status == "clarify":
            for m in r.suggestions:
                print(f"   - {m.question}")
        if q.lower() in {"exit", "quit", "bye"}:
            break


if __name__ == "__main__":
    main()
