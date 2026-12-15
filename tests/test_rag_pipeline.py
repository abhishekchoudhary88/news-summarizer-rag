"""
Unit tests for rag_pipeline.py, answer_generator.py, and auth/chat_store.

Run with: pytest tests/ -v
"""

import os
import sys

import faiss
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from answer_generator import build_retrieval_query, generate_answer
import auth
import chat_store
from rag_pipeline import NewsRAGStore


class _FakeModel:
    """Deterministic lightweight embedding model for unit tests."""

    def encode(self, texts, show_progress_bar=False, normalize_embeddings=True):
        vecs = []
        for text in texts:
            lower = text.lower()
            v = np.array(
                [
                    1.0 if "ai" in lower or "tech" in lower else 0.1,
                    1.0 if "rbi" in lower or "bank" in lower else 0.1,
                    1.0 if "jaipur" in lower or "rajasthan" in lower else 0.1,
                ],
                dtype="float32",
            )
            if normalize_embeddings:
                norm = np.linalg.norm(v)
                if norm > 0:
                    v = v / norm
            vecs.append(v)
        return np.vstack(vecs)


def test_chunk_article_combines_title_and_summary():
    article = {
        "title": "Breaking News",
        "summary": "Something important happened.",
        "link": "http://example.com",
        "source": "Test Source",
    }
    chunks = NewsRAGStore.chunk_article(article)

    assert len(chunks) == 1
    assert "Breaking News" in chunks[0]
    assert "Something important happened." in chunks[0]


def test_chunk_article_returns_single_chunk_for_short_article():
    article = {"title": "T", "summary": "S", "link": "", "source": ""}
    chunks = NewsRAGStore.chunk_article(article)
    assert isinstance(chunks, list)
    assert len(chunks) == 1


def test_chunk_article_splits_long_article_with_overlap():
    long_summary = " ".join(f"word{i}" for i in range(60))
    article = {"title": "Long Title", "summary": long_summary}
    chunks = NewsRAGStore.chunk_article(article, chunk_size=25, overlap=5)

    assert len(chunks) >= 3
    assert "word0" in chunks[0]
    assert "word59" in chunks[-1]


def test_retrieve_returns_empty_list_when_index_not_built():
    store = NewsRAGStore.__new__(NewsRAGStore)
    store.index = None
    store.chunks = []
    store.chunk_metadata = []

    assert store.retrieve("any query") == []


def test_retrieve_ignores_minus_one_indices_and_filters_categories():
    store = NewsRAGStore(model=_FakeModel())
    articles = [
        {"title": "RBI keeps repo rate steady", "summary": "Central bank update", "source": "BBC Business", "category": "Business", "link": "https://a"},
        {"title": "AI model breakthrough in tech", "summary": "New tech release", "source": "BBC Technology", "category": "Technology", "link": "https://b"},
    ]
    store.build_index(articles)

    # Request top_k larger than corpus size (2) so FAISS pads with -1
    all_results = store.retrieve("AI tech update", top_k=5)
    assert len(all_results) == 2
    assert all_results[0]["metadata"]["title"] == "AI model breakthrough in tech"

    biz_only = store.retrieve("AI tech update", top_k=5, categories=["Business"])
    assert len(biz_only) == 1
    assert biz_only[0]["metadata"]["category"] == "Business"


def test_build_retrieval_query_expands_followup():
    history = [
        {"role": "user", "content": "What did RBI announce about interest rates?"},
        {"role": "assistant", "content": "RBI kept the repo rate unchanged."},
    ]
    expanded = build_retrieval_query("Tell me more about it", history)
    assert "RBI" in expanded
    assert "Tell me more" in expanded


def test_generate_answer_handles_missing_api_key():
    out = generate_answer("test", [], api_key="")
    assert "API key" in out


def test_bilingual_rajasthan_retrieval_matches_hindi_from_english_query():
    store = NewsRAGStore(model=_FakeModel())
    articles = [
        {"title": "जोधपुर में भारी बारिश से मौसम सुहावना", "summary": "मारवाड़ क्षेत्र में अलर्ट", "source": "Dainik Bhaskar Rajasthan", "category": "Rajasthan", "link": "https://raj1"},
        {"title": "Global stock markets rally on tech earnings", "summary": "Wall Street gains", "source": "BBC Business", "category": "Business", "link": "https://biz1"},
    ]
    store.build_index(articles)

    results = store.retrieve("jodhpur weather rain", top_k=3)
    assert len(results) >= 1
    assert results[0]["metadata"]["category"] == "Rajasthan"
    assert "जोधपुर" in results[0]["metadata"]["title"]


def test_auth_and_chat_persistence(tmp_path, monkeypatch):
    test_db = str(tmp_path / "test_users.db")
    monkeypatch.setattr(auth, "DB_PATH", test_db)
    monkeypatch.setattr(chat_store, "DB_PATH", test_db)

    ok, _ = auth.signup("User@Example.com", "secret123")
    assert ok is True

    ok_dup, _ = auth.signup("user@example.com", "secret123")
    assert ok_dup is False

    ok_login, _ = auth.login("user@example.com", "secret123")
    assert ok_login is True

    ok_bad, _ = auth.login("user@example.com", "wrongpass")
    assert ok_bad is False

    sid, _ = chat_store.create_session("user@example.com", "My Chat")
    chat_store.append_message(
        sid,
        "assistant",
        "Answer text",
        "10:00 AM",
        sources=[{"title": "Headline", "link": "https://example.com", "source": "BBC", "score": 88.5}],
    )
    loaded = chat_store.load_user_sessions("user@example.com")
    assert sid in loaded
    assert loaded[sid]["messages"][0]["sources"][0]["score"] == 88.5
