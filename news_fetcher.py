"""
News Fetcher
------------
Fetches, cleans, deduplicates, and ranks live news articles concurrently from
pan-India, Rajasthan, and global RSS feeds.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import html
import re
import time

from bs4 import BeautifulSoup
import feedparser
import requests

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT_SECONDS = 6

RSS_FEEDS = {
    # Pan-India National & Major Hubs
    "India Top Headlines": "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
    "भारत मुख्य समाचार": "https://news.google.com/rss?hl=hi-IN&gl=IN&ceid=IN:hi",
    "NDTV Top Stories": "https://feeds.feedburner.com/ndtvnews-top-stories",
    "The Hindu / Indian Express": "https://news.google.com/rss/search?q=(site:thehindu.com+OR+site:indianexpress.com)+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
    "Delhi, UP & North India": "https://news.google.com/rss/search?q=(Delhi+OR+Lucknow+OR+Noida+OR+Chandigarh+OR+Punjab+OR+Haryana)+news+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    "Mumbai, Maharashtra & Gujarat": "https://news.google.com/rss/search?q=(Mumbai+OR+Maharashtra+OR+Pune+OR+Ahmedabad+OR+Gujarat)+news+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    "South India (Bengaluru/Hyderabad/Chennai)": "https://news.google.com/rss/search?q=(Bengaluru+OR+Hyderabad+OR+Chennai+OR+Kerala+OR+Tamil+Nadu)+news+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    "East & Central India (Bihar/MP/Bengal)": "https://news.google.com/rss/search?q=(Bihar+OR+Patna+OR+Bhopal+OR+Indore+OR+Kolkata+OR+Odisha)+news+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    # Economy, Tech & Sports
    "India Business & RBI": "https://news.google.com/rss/search?q=(India+economy+OR+RBI+OR+Sensex+OR+Nifty+OR+startup)+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    "BBC Technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "India Sports & Cricket": "https://news.google.com/rss/search?q=(India+cricket+OR+BCCI+OR+IPL+OR+sports)+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    # Comprehensive Rajasthan Coverage
    "Rajasthan Top News": "https://news.google.com/rss/search?q=Rajasthan+news+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
    "Jaipur, Sikar & Alwar": "https://news.google.com/rss/search?q=(Jaipur+OR+Sikar+OR+Alwar+OR+Jhunjhunu+OR+Bharatpur)+Rajasthan+when:2d&hl=hi-IN&gl=IN&ceid=IN:hi",
    "Jodhpur, Udaipur, Kota & Bikaner": "https://news.google.com/rss/search?q=(Jodhpur+OR+Udaipur+OR+Kota+OR+Ajmer+OR+Bikaner+OR+Barmer)+when:2d&hl=hi-IN&gl=IN&ceid=IN:hi",
    "Dainik Bhaskar Rajasthan": "https://news.google.com/rss/search?q=site:bhaskar.com+Rajasthan+when:2d&hl=hi-IN&gl=IN&ceid=IN:hi",
    "Rajasthan Patrika": "https://news.google.com/rss/search?q=site:patrika.com+Rajasthan+when:2d&hl=hi-IN&gl=IN&ceid=IN:hi",
    # Global
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
}

FEED_CATEGORIES = {
    "India Top Headlines": "India National",
    "भारत मुख्य समाचार": "India National",
    "NDTV Top Stories": "India National",
    "The Hindu / Indian Express": "India National",
    "Delhi, UP & North India": "India Regions",
    "Mumbai, Maharashtra & Gujarat": "India Regions",
    "South India (Bengaluru/Hyderabad/Chennai)": "India Regions",
    "East & Central India (Bihar/MP/Bengal)": "India Regions",
    "India Business & RBI": "Business & Tech",
    "BBC Technology": "Business & Tech",
    "India Sports & Cricket": "Sports",
    "Rajasthan Top News": "Rajasthan",
    "Jaipur, Sikar & Alwar": "Rajasthan",
    "Jodhpur, Udaipur, Kota & Bikaner": "Rajasthan",
    "Dainik Bhaskar Rajasthan": "Rajasthan",
    "Rajasthan Patrika": "Rajasthan",
    "BBC World": "World",
}

_HIGHLIGHT_KEYWORDS = {
    "breaking", "live", "supreme court", "parliament", "cabinet", "pm modi",
    "modi", "rbi", "budget", "election", "isro", "alert", "weather", "rain",
    "sensex", "nifty", "policy", "bill", "exam", "result", "chief minister",
    "cm", "government", "india", "rajasthan", "jaipur", "delhi", "mumbai",
    "ब्रेकिंग", "सुप्रीम कोर्ट", "प्रधानमंत्री", "मुख्यमंत्री", "सरकार", "अलर्ट",
    "मौसम", "बारिश", "परीक्षा", "बजट", "चुनाव", "बड़ी खबर", "फैसला",
}


def clean_html(raw_text: str) -> str:
    """Strip HTML tags, decode entities, and collapse whitespace."""
    if not raw_text:
        return ""
    unescaped = html.unescape(str(raw_text))
    soup = BeautifulSoup(unescaped, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _extract_published(entry) -> tuple[str, float]:
    """Extract a readable publish timestamp and epoch seconds from an entry."""
    parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed_time:
        try:
            ts = time.mktime(parsed_time)
            readable = datetime.fromtimestamp(ts).strftime("%d %b, %I:%M %p")
            return readable, ts
        except (TypeError, ValueError, OverflowError):
            pass

    raw_pub = entry.get("published", "") or entry.get("updated", "")
    return clean_html(raw_pub)[:32], 0.0


def _normalize_title(title: str) -> str:
    """Normalize headline text for lightweight deduplication."""
    return re.sub(r"[^a-z0-9\u0900-\u097f]+", "", title.lower())


def _fetch_single_feed(
    feed_name: str,
    url: str,
    limit_per_feed: int,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> tuple[list[dict], str | None]:
    """Fetch and parse a single RSS feed with timeout and HTML cleanup."""
    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        response.raise_for_status()
        feed = feedparser.parse(response.content)
    except requests.RequestException as exc:
        return [], f"{feed_name}: network/HTTP error ({exc})"
    except Exception as exc:
        return [], f"{feed_name}: failed to parse feed ({exc})"

    entries = getattr(feed, "entries", None) or []
    if not entries:
        return [], f"{feed_name}: no articles found (feed empty or blocked)"

    articles = []
    category = FEED_CATEGORIES.get(feed_name, "General")

    for entry in entries[:limit_per_feed]:
        title = clean_html(entry.get("title", ""))
        summary = clean_html(entry.get("summary", "") or entry.get("description", ""))
        link = (entry.get("link", "") or "").strip()
        if not title:
            continue

        published, published_ts = _extract_published(entry)
        articles.append({
            "title": title,
            "summary": summary if summary and summary != title else "",
            "link": link,
            "source": feed_name,
            "category": category,
            "published": published,
            "published_ts": published_ts,
        })

    return articles, None


def extract_top_highlights(articles: list[dict], max_items: int = 6) -> list[dict]:
    """
    Select today's most important news stories balanced across India, Rajasthan,
    Business/Tech, and World using impact keywords and recency.
    """
    if not articles:
        return []

    scored: list[tuple[float, dict]] = []
    for art in articles:
        text = f"{art.get('title', '')} {art.get('summary', '')}".lower()
        keyword_hits = sum(1 for kw in _HIGHLIGHT_KEYWORDS if kw in text)
        cat = art.get("category", "")
        cat_bonus = 2.0 if cat in ("India National", "Rajasthan") else 1.0
        ts = float(art.get("published_ts", 0.0) or 0.0)
        # Normalize recency modestly so impact keywords + freshness both count
        recency_bonus = (ts / 1_000_000_000.0) if ts > 0 else 0.0
        importance = keyword_hits * 3.0 + cat_bonus + recency_bonus
        scored.append((importance, art))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    # Pick diverse highlights across categories (at most 2 per category unless small pool)
    selected = []
    cat_counts: dict[str, int] = {}
    for _, art in scored:
        cat = art.get("category", "General")
        if cat_counts.get(cat, 0) >= 2:
            continue
        selected.append(art)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if len(selected) >= max_items:
            break

    if len(selected) < max_items:
        seen_titles = {a["title"] for a in selected}
        for _, art in scored:
            if art["title"] not in seen_titles:
                selected.append(art)
                seen_titles.add(art["title"])
            if len(selected) >= max_items:
                break

    return selected


def fetch_articles(
    selected_feeds=None,
    limit_per_feed: int = 10,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> tuple[list[dict], list[str]]:
    """
    Fetch articles concurrently from selected RSS feeds, clean HTML, and deduplicate.

    Returns:
        (articles, errors)
    """
    if selected_feeds is None:
        selected_feeds = list(RSS_FEEDS.keys())

    valid_feeds = [(name, RSS_FEEDS[name]) for name in selected_feeds if name in RSS_FEEDS]
    if not valid_feeds or limit_per_feed <= 0:
        return [], []

    raw_articles = []
    errors = []

    max_workers = min(16, len(valid_feeds))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_fetch_single_feed, name, url, limit_per_feed, timeout): name
            for name, url in valid_feeds
        }
        for future in as_completed(future_map):
            feed_articles, err = future.result()
            if err:
                errors.append(err)
            else:
                raw_articles.extend(feed_articles)

    raw_articles.sort(key=lambda item: item.get("published_ts", 0.0), reverse=True)

    seen_links = set()
    seen_titles = set()
    deduped = []
    for article in raw_articles:
        norm_title = _normalize_title(article["title"])
        link = article.get("link", "")
        if (link and link in seen_links) or (norm_title and norm_title in seen_titles):
            continue
        if link:
            seen_links.add(link)
        if norm_title:
            seen_titles.add(norm_title)
        deduped.append(article)

    return deduped, errors
