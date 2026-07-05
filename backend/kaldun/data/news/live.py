"""Live news connectors: GDELT 2.0 DOC API + curated RSS (production path).

Same Article schema as the synthetic wire; select with KALDUN_NEWS_SOURCE=live.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from kaldun.config import Settings
from kaldun.data.news.synthetic import Article

GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = (
    '(oil OR opec OR brent OR "strait of hormuz" OR tanker OR cpi OR inflation '
    'OR "federal reserve" OR fomc OR recession) sourcelang:eng'
)
RSS_FEEDS = [
    "https://feeds.reuters.com/reuters/businessNews",
    "https://www.federalreserve.gov/feeds/press_all.xml",
    "https://www.eia.gov/rss/todayinenergy.xml",
]


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, max=20))
def _gdelt_day(d: date) -> list[dict]:
    r = httpx.get(
        GDELT_DOC,
        params={
            "query": QUERY, "mode": "artlist", "format": "json", "maxrecords": 120,
            "startdatetime": d.strftime("%Y%m%d000000"),
            "enddatetime": d.strftime("%Y%m%d235959"),
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json().get("articles", [])


def fetch_gdelt(start: date, end: date) -> list[Article]:
    out: list[Article] = []
    d = start
    seen: set[str] = set()
    while d <= end:
        for i, a in enumerate(_gdelt_day(d)):
            title = (a.get("title") or "").strip()
            if not title or title.lower() in seen:  # dedupe
                continue
            seen.add(title.lower())
            ts = a.get("seendate", d.strftime("%Y%m%d") + "120000")
            out.append(
                Article(
                    id=f"gdelt_{d.isoformat()}_{i:04d}",
                    published_at=datetime.strptime(ts[:14], "%Y%m%d%H%M%S"),
                    source=a.get("domain", "gdelt"),
                    headline=title,
                    snippet="",
                    bucket_truth="",  # unknown for live articles
                    event_id=None,
                )
            )
        d += timedelta(days=1)
    return out


def fetch_rss() -> list[Article]:
    import feedparser  # [live] extra

    out: list[Article] = []
    for feed_url in RSS_FEEDS:
        parsed = feedparser.parse(feed_url)
        for j, e in enumerate(parsed.entries):
            ts = getattr(e, "published_parsed", None)
            when = datetime(*ts[:6]) if ts else datetime.utcnow()
            out.append(
                Article(
                    id=f"rss_{abs(hash(feed_url)) % 999:03d}_{j:04d}",
                    published_at=when,
                    source=parsed.feed.get("title", feed_url),
                    headline=e.get("title", ""),
                    snippet=e.get("summary", "")[:280],
                    bucket_truth="",
                    event_id=None,
                )
            )
    return out


def fetch_all(settings: Settings) -> list[Article]:
    arts = fetch_gdelt(settings.world_start, settings.asof_date) + fetch_rss()
    arts = [a for a in arts if a.headline]
    arts.sort(key=lambda a: a.published_at)
    return arts
