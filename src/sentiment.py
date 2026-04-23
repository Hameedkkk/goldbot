from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@dataclass
class SentimentSnapshot:
    score: float
    sampled_headlines: int


class GoldSentimentFilter:
    def __init__(self) -> None:
        self._analyzer = SentimentIntensityAnalyzer()
        self._feeds = [
            "https://www.investing.com/rss/news_25.rss",
            "https://www.fxstreet.com/rss/news",
            "https://www.kitco.com/rss/",
        ]
        self._keywords = ["gold", "xau", "fed", "inflation", "usd", "dollar", "yield", "rates"]

    def score(self) -> SentimentSnapshot:
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=8)

        collected_scores: list[float] = []
        used = 0

        for feed_url in self._feeds:
            parsed = feedparser.parse(feed_url)
            for entry in parsed.entries[:40]:
                title = str(getattr(entry, "title", "")).lower()
                if not any(k in title for k in self._keywords):
                    continue

                published_parsed = getattr(entry, "published_parsed", None)
                if published_parsed is not None:
                    published_dt = datetime(*published_parsed[:6], tzinfo=timezone.utc)
                    if published_dt < cutoff:
                        continue

                compound = self._analyzer.polarity_scores(title)["compound"]
                collected_scores.append(compound)
                used += 1

        if not collected_scores:
            return SentimentSnapshot(score=0.0, sampled_headlines=0)

        avg_score = float(sum(collected_scores) / len(collected_scores))
        return SentimentSnapshot(score=avg_score, sampled_headlines=used)
