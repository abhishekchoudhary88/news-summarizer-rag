"""
Unit tests for news_fetcher.py

Run with: pytest tests/test_news_fetcher.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import news_fetcher


class FakeEntry(dict):
    """Mimics feedparser's entry object."""

    def get(self, key, default=""):
        return dict.get(self, key, default)


class FakeFeed:
    def __init__(self, entries):
        self.entries = entries


class FakeResponse:
    def __init__(self, content=b"<rss/>", status_code=200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise news_fetcher.requests.HTTPError(f"HTTP {self.status_code}")


def test_fetch_articles_parses_and_cleans_entries(monkeypatch):
    fake_entries = [
        FakeEntry(
            title="Test Headline 1",
            summary="<p>Summary <b>one</b> &amp; more</p>",
            link="http://example.com/1",
        ),
        FakeEntry(
            title="Test Headline 2",
            summary="Summary 2",
            link="http://example.com/2",
        ),
    ]

    monkeypatch.setattr(
        news_fetcher.requests,
        "get",
        lambda url, headers=None, timeout=8: FakeResponse(),
    )
    monkeypatch.setattr(
        news_fetcher.feedparser,
        "parse",
        lambda content: FakeFeed(fake_entries),
    )

    articles, errors = news_fetcher.fetch_articles(selected_feeds=["BBC World"], limit_per_feed=10)

    assert errors == []
    assert len(articles) == 2
    assert articles[0]["title"] == "Test Headline 1"
    assert articles[0]["summary"] == "Summary one & more"
    assert articles[0]["source"] == "BBC World"
    assert articles[0]["category"] == "World"


def test_fetch_articles_respects_limit_per_feed(monkeypatch):
    fake_entries = [
        FakeEntry(title=f"Headline {i}", summary=f"Summary {i}", link=f"http://x.com/{i}")
        for i in range(20)
    ]

    monkeypatch.setattr(
        news_fetcher.requests,
        "get",
        lambda url, headers=None, timeout=8: FakeResponse(),
    )
    monkeypatch.setattr(
        news_fetcher.feedparser,
        "parse",
        lambda content: FakeFeed(fake_entries),
    )

    articles, errors = news_fetcher.fetch_articles(selected_feeds=["BBC World"], limit_per_feed=5)

    assert errors == []
    assert len(articles) == 5


def test_fetch_articles_deduplicates_identical_titles(monkeypatch):
    fake_entries = [
        FakeEntry(title="Duplicate Story", summary="First", link="http://x.com/a"),
        FakeEntry(title="Duplicate Story", summary="Second", link="http://x.com/b"),
    ]

    monkeypatch.setattr(
        news_fetcher.requests,
        "get",
        lambda url, headers=None, timeout=8: FakeResponse(),
    )
    monkeypatch.setattr(
        news_fetcher.feedparser,
        "parse",
        lambda content: FakeFeed(fake_entries),
    )

    articles, errors = news_fetcher.fetch_articles(selected_feeds=["BBC World"], limit_per_feed=10)

    assert errors == []
    assert len(articles) == 1


def test_fetch_articles_handles_empty_feed_list():
    articles, errors = news_fetcher.fetch_articles(selected_feeds=[], limit_per_feed=10)
    assert articles == []
    assert errors == []


def test_fetch_articles_captures_network_errors(monkeypatch):
    def failing_get(url, headers=None, timeout=8):
        raise news_fetcher.requests.Timeout("timed out")

    monkeypatch.setattr(news_fetcher.requests, "get", failing_get)

    articles, errors = news_fetcher.fetch_articles(selected_feeds=["BBC World"], limit_per_feed=5)

    assert articles == []
    assert len(errors) == 1
    assert "BBC World" in errors[0]


def test_extract_top_highlights_prioritizes_important_diverse_stories():
    sample = [
        {"title": "Local cafe opens in town", "summary": "New coffee", "category": "India Regions", "published_ts": 100.0},
        {"title": "RBI announces key interest rate policy decision", "summary": "Economy update", "category": "Business & Tech", "published_ts": 200.0},
        {"title": "Supreme Court issues major verdict on Parliament bill", "summary": "National breaking", "category": "India National", "published_ts": 300.0},
        {"title": "Jaipur Rajasthan weather alert for heavy rain", "summary": "IMD alert", "category": "Rajasthan", "published_ts": 250.0},
    ]
    highlights = news_fetcher.extract_top_highlights(sample, max_items=3)
    assert len(highlights) == 3
    titles = [h["title"] for h in highlights]
    assert any("Supreme Court" in t for t in titles)
    assert any("RBI" in t for t in titles)
    assert any("Rajasthan" in t for t in titles)
