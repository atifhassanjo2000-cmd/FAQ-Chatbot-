# 🛍️ CodeAlpha_FAQChatbot

An NLP-powered FAQ chatbot built for the **CodeAlpha AI Internship (Task 2)**. It answers customer questions for a fictional e-commerce store, *ShopEasy*, by matching each question to the most similar FAQ.

## Features
- **NLTK preprocessing**: normalisation, tokenisation, stop-word removal, lemmatisation (negations preserved)
- **Hybrid matching**: word-level TF-IDF (1-2 grams) + character n-gram TF-IDF, combined via **cosine similarity**. The character part makes it tolerant of typos ("pasword").
- **Multiple phrasings per FAQ** for better recall
- **Confidence thresholds**: confident answer / "Did you mean…?" suggestions / graceful fallback
- Small-talk handling (hello, thanks, bye)
- **Streamlit chat UI** with sidebar examples, topic browser, confidence display, 👍/👎 feedback, transcript download
- **Analytics**: unanswered questions and feedback are logged to `logs/*.csv` so FAQs can be improved
- Terminal version (`cli.py`) and **pytest** unit tests

## How it works
```
user question -> clean/tokenise/lemmatise (NLTK)
              -> TF-IDF vectors (word + char)
              -> cosine similarity vs. every FAQ phrasing
              -> best FAQ score >= 0.45 ? answer : >= 0.22 ? suggestions : fallback
```

## Setup
```bash
git clone https://github.com/<your-username>/CodeAlpha_FAQChatbot.git
cd CodeAlpha_FAQChatbot
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py          # web UI
python cli.py                 # terminal UI
pytest                        # run tests
```
NLTK data (stopwords, wordnet) downloads automatically on first run.

## Use your own FAQs
Edit `data/faqs.json`:
```json
{"id": 0, "category": "Orders", "question": "How do I place an order?",
 "answer": "...", "variants": ["How can I buy something?"]}
```

## Project structure
```
app.py                Streamlit UI
cli.py                Terminal UI
chatbot/preprocess.py NLTK text pipeline
chatbot/engine.py     TF-IDF + cosine similarity engine
data/faqs.json        FAQ knowledge base
tests/                pytest suite
```
## 🚀 Live Demo
[Click here to open the FAQ Chatbot](https://erm93hyuhxzxvqlddmgzru.streamlit.app)
## Ideas for future work
Semantic embeddings (sentence-transformers), multilingual support, conversation memory, deployment on Streamlit Community Cloud.
