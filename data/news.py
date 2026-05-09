"""
News data layer — CryptoNews API (cryptonews-api.com).

Responsibilities:
  - Fetch recent Bitcoin news from CryptoNews API
  - Score and rank by relevance to Bitcoin price
  - Return top 10 most relevant articles

Used by: graph/news_node.py
"""

import os
import time
from datetime import date, timedelta

import requests

# ── Constants ─────────────────────────────────────────────────────────────────

_API_BASE     = "https://cryptonews-api.com/api/v1/category"
_MAX_ARTICLES = 10   # top 10 most relevant sent to LLM
_MAX_RETRIES  = 3

# Keywords that indicate HIGH relevance to BTC price
_HIGH_RELEVANCE = [
    "etf", "sec", "regulation", "ban", "legal", "government",
    "adoption", "institutional", "blackrock", "fidelity", "microstrategy",
    "federal reserve", "fed rate", "inflation", "cpi", "interest rate",
    "whale", "exchange", "hack", "halving", "mining",
    "bitcoin price", "btc price", "rally", "crash", "all-time high",
]

# Keywords that indicate LOW relevance (noise)
_LOW_RELEVANCE = [
    "casino", "gambling", "slot", "poker", "astrologer", "horoscope",
    "celebrity", "family feud", "meme stock",
    "ransom note", "missing person",
    "lawsuit filed", "offshore gambling",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fetch_raw_articles(for_date: date | None = None) -> list[dict]:
    """Call CryptoNews API with retry — fetches BTC news, up to 50 articles.

    Live mode (for_date is None): no `date` param, returns latest articles.
    Backtest mode (for_date set): passes `date=MMDDYYYY-MMDDYYYY` covering the
        24h ending at for_date, which mirrors the live "last 24h" behavior
        without leaking any post-decision news. Single-date format returns
        HTTP 422 from this API — only ranges are accepted.
    """
    token = os.getenv("CRYPTONEWS_API_TOKEN")
    if not token:
        raise ValueError("CRYPTONEWS_API_TOKEN missing in .env")

    params = {
        "section":  "alltickers",
        "tickers":  "BTC",
        "items":    50,
        "token":    token,
    }
    if for_date is not None:
        prev = for_date - timedelta(days=1)
        params["date"] = f"{prev.strftime('%m%d%Y')}-{for_date.strftime('%m%d%Y')}"

    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.get(_API_BASE, params=params, timeout=20)
            response.raise_for_status()
            data = response.json()

            articles = data.get("data", [])
            print(f"  Fetched {len(articles)} articles from CryptoNews API"
                  + (f" (as of {for_date})" if for_date else ""))
            return articles

        except requests.exceptions.RequestException as e:
            print(f"  CryptoNews API request failed (attempt {attempt + 1}/{_MAX_RETRIES}): {e}")
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(3)


def _score_article(title: str, text: str) -> int:
    """
    Score an article by relevance to Bitcoin price.
    Higher = more relevant.

    +2 per high-relevance keyword match
    -3 per low-relevance keyword match (noise penalized harder)
    """
    combined = (title + " " + text).lower()
    score = 0
    for kw in _HIGH_RELEVANCE:
        if kw in combined:
            score += 2
    for kw in _LOW_RELEVANCE:
        if kw in combined:
            score -= 3
    return score


def _filter_and_rank(articles: list[dict]) -> list[dict]:
    """
    1. Remove duplicates and empty titles.
    2. Score each article by relevance.
    3. Sort by score (desc), then by recency (desc) as tiebreaker.
    4. Return top _MAX_ARTICLES.
    """
    seen   = set()
    scored = []

    for a in articles:
        title = (a.get("title") or "").strip()
        if not title or title in seen:
            continue
        seen.add(title)

        text         = (a.get("text") or "")[:300]
        source       = a.get("source_name", "Unknown")
        published_at = a.get("date", "")
        sentiment    = a.get("sentiment", "")
        score        = _score_article(title, text)

        # Boost articles with built-in sentiment from the API
        if sentiment == "Positive":
            score += 1
        elif sentiment == "Negative":
            score += 1  # negative news is still relevant to BTC price

        scored.append({
            "title":        title,
            "description":  text,
            "source":       source,
            "published_at": published_at,
            "sentiment":    sentiment,
            "score":        score,
        })

    # Sort: highest score first, then newest first as tiebreaker
    scored.sort(key=lambda x: (x["score"], x["published_at"]), reverse=True)

    print(f"  After filtering: {len(scored)} unique articles")
    top = scored[:_MAX_ARTICLES]
    print(f"  Top {len(top)} by relevance score:")
    for a in top:
        print(f"    [{a['score']:+d}] [{a['sentiment']}] {a['title'][:70]}")

    return top


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_btc_news(for_date: date | None = None) -> list[dict]:
    """
    Fetch BTC news from CryptoNews API.
    Returns top 10 most relevant articles, scored and ranked.

    Args:
        for_date: if set, return news from the 24h ending at this date
                  (backtest mode). If None, return latest 24h (live mode).

    Returns:
        List of dicts: [{ "title", "description", "source", "published_at", "sentiment", "score" }]
    """
    articles = _fetch_raw_articles(for_date=for_date)
    return _filter_and_rank(articles)
