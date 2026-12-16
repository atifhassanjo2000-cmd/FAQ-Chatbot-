"""Streamlit chat UI:  streamlit run app.py"""
import csv
from datetime import datetime
from pathlib import Path

import streamlit as st

from chatbot.engine import FAQEngine

ROOT = Path(__file__).parent
st.set_page_config(page_title="ShopEasy FAQ Bot", page_icon="🛍️", layout="centered")


@st.cache_resource
def load_engine() -> FAQEngine:
    return FAQEngine(ROOT / "data" / "faqs.json", log_path=ROOT / "logs" / "unanswered.csv")


def save_feedback(idx: int) -> None:
    value = st.session_state.get(f"fb_{idx}")
    if value is None:
        return
    msg = st.session_state.messages[idx]
    path = ROOT / "logs" / "feedback.csv"
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "question", "answer", "thumbs_up"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), msg.get("query", ""),
                    msg["content"], value])


bot = load_engine()
WELCOME = "Hi! 👋 I'm the ShopEasy assistant. Ask me about orders, shipping, returns, payments or your account."
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": WELCOME}]

# ---------- sidebar ----------
with st.sidebar:
    st.title("🛍️ ShopEasy Help")
    st.caption("NLP FAQ chatbot · TF-IDF + cosine similarity")
    st.subheader("Try asking")
    for faq in bot.faqs[::4][:6]:
        if st.button(faq["question"], use_container_width=True):
            st.session_state.queued = faq["question"]
    with st.expander("Browse by topic"):
        for cat in bot.categories:
            st.markdown(f"**{cat}**")
            for f in bot.faqs:
                if f["category"] == cat:
                    st.caption(f"• {f['question']}")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = [{"role": "assistant", "content": WELCOME}]
        st.rerun()
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages)
    st.download_button("⬇️ Download transcript", transcript, "chat_transcript.txt", use_container_width=True)

# ---------- chat ----------
st.header("Customer Support Assistant")
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("caption"):
            st.caption(m["caption"])
        if m["role"] == "assistant" and m.get("query"):
            st.feedback("thumbs", key=f"fb_{i}", on_change=save_feedback, args=(i,))

prompt = st.chat_input("Type your question…") or st.session_state.pop("queued", None)
if prompt:
    r = bot.ask(prompt)
    content = r.answer
    caption = None
    if r.status == "clarify":
        content += "\n\n" + "\n".join(f"- **{m.question}** → {m.answer}" for m in r.suggestions[:2])
    if r.status in {"answer", "clarify", "fallback"}:
        caption = f"Confidence {r.confidence:.0%}" + (f" · Topic: {r.match.category}" if r.match else "")
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {"role": "assistant", "content": content, "caption": caption, "query": prompt})
    st.rerun()
