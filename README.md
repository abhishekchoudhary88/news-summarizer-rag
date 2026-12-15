# ⚡ BharatPulse AI — All-India & Rajasthan Live News Chatbot (RAG-Powered)

A real-time conversational AI application that ingests live news across pan-India, Rajasthan, Business/Tech, Sports, and World RSS feeds, highlights each day's most important stories automatically, and answers user questions via Google Gemini with persistent source attribution.

## Key Features

- **Concurrent Live RSS Ingestion** — Fetches BBC, NDTV, Google News India/Rajasthan, Dainik Bhaskar, Rajasthan Patrika, and Aaj Tak in parallel with HTTP timeouts, HTML sanitization, and headline deduplication.
- **Hybrid RAG Retrieval** — Local `all-MiniLM-L6-v2` normalized embeddings + FAISS `IndexFlatIP` cosine search boosted by lexical keyword matching and category filtering.
- **Follow-Up Query Expansion & Memory** — Expands short follow-up prompts using recent conversation turns so retrieval stays on-topic.
- **Persistent Source Attribution** — Every grounded answer saves and displays clickable source cards with publisher, category, publish timestamp, and match score.
- **One-Click Daily Briefing** — Synthesizes an executive briefing across today's top stories.
- **Live Feed Explorer & Analytics** — Browse/filter all fetched articles, jump straight into chat via **Ask AI →**, and inspect live source/category distribution charts.
- **SQLite Persistence & Optional Accounts** — Chat sessions survive reloads in Guest Mode or under a personal SQLite account (`PBKDF2-HMAC-SHA256` password hashing).

## Module Breakdown

| Module | Responsibility |
|---|---|
| `news_fetcher.py` | Concurrent RSS fetching, timeouts, BeautifulSoup HTML cleanup, and deduplication |
| `rag_pipeline.py` | Sliding-window chunking, normalized embeddings, FAISS `IndexFlatIP`, hybrid scoring |
| `answer_generator.py` | Follow-up query expansion, Gemini prompting, error handling, daily briefing |
| `auth.py` | SQLite email/password signup & login with PBKDF2-HMAC-SHA256 |
| `chat_store.py` | SQLite persistence for chat sessions, messages, and source attributions |
| `app.py` | Streamlit UI (`Ask AI`, `Live Feed`, `Source Analytics`) |
| `tests/` | Unit tests for fetcher, chunking, FAISS retrieval, query expansion, auth, and storage |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Your Gemini API Key

Copy `env.example` to `.env` and add your free key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey):

```bash
cp env.example .env
```

```env
GEMINI_API_KEY=your_actual_key_here
```

*(You can also paste the key directly in the app sidebar or set it in `.streamlit/secrets.toml`.)*

### 3. Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Running Tests

```bash
pytest tests/ -v
```

## Running with Docker

```bash
docker build -t bharatpulse-ai .
docker run -p 8501:8501 --env-file .env bharatpulse-ai
```
