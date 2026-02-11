"""Scrapers for public US market news sources.

Sources:
- Finviz quote news tables
- Yahoo Finance RSS headlines
"""

from __future__ import annotations

import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm import tqdm

from analyze import map_topics_to_stocks
from database import bulk_insert_topics, init_db
from utils import clean_text, normalize_series, now_iso, safe_sleep


PLATFORM_WEIGHTS = {
    "finviz": 1.3,
    "yahoo": 1.2,
}

DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AMD",
    "NFLX",
    "INTC",
    "AVGO",
    "QCOM",
    "JPM",
    "BAC",
    "GS",
    "V",
    "MA",
    "UNH",
    "LLY",
    "JNJ",
    "PFE",
    "XOM",
    "CVX",
    "BA",
    "CAT",
    "GE",
    "WMT",
    "COST",
    "DIS",
    "KO",
]


class SocialScraper:
    """Scraper for public US market/news sources."""

    def __init__(self, db_path: str = "social_topics.db", headless: bool = True) -> None:
        load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
        self.db_path = db_path
        self.headless = headless
        self.session = requests.Session()
        self.session.headers.update(self._default_headers())

    def _default_headers(self) -> Dict[str, str]:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xml;q=0.9,*/*;q=0.8",
            "Connection": "keep-alive",
        }

    def _sleep_polite(self) -> None:
        safe_sleep(random.uniform(1.0, 2.5))

    def _headline_score(self, text: str) -> float:
        text = clean_text(text)
        if not text:
            return 0.0
        return min(len(text), 80) / 10.0

    def _calc_heat_score(self, row: Dict[str, object]) -> float:
        platform = str(row.get("platform", "")).lower()
        rank = row.get("rank")
        mentions = int(row.get("mentions", 0) or 0)
        platform_weight = PLATFORM_WEIGHTS.get(platform, 1.0)
        rank_score = (100 - int(rank)) if isinstance(rank, int) else 0
        return platform_weight * rank_score + math.log(mentions + 1) + self._headline_score(
            str(row.get("topic", ""))
        )

    def _abs_url(self, base: str, href: str | None) -> str:
        if not href:
            return base
        if href.startswith("http"):
            return href
        if href.startswith("//"):
            return "https:" + href
        if href.startswith("/"):
            return base.rstrip("/") + href
        return base.rstrip("/") + "/" + href

    def _topic_search_url(self, platform: str, topic: str) -> str:
        q = quote(topic)
        if platform == "finviz":
            return f"https://finviz.com/search.ashx?p={q}"
        if platform == "yahoo":
            return f"https://finance.yahoo.com/lookup?s={q}"
        return ""

    def _get_tickers(self) -> List[str]:
        raw = os.getenv("US_TICKERS", "")
        if not raw.strip():
            return DEFAULT_TICKERS
        tickers = []
        for t in raw.split(","):
            t = t.strip().upper()
            if re.fullmatch(r"[A-Z]{1,5}(?:\.[A-Z])?", t):
                tickers.append(t)
        return tickers or DEFAULT_TICKERS

    def scrape_finviz_news(self, tickers: List[str], per_ticker: int = 8) -> List[Dict[str, object]]:
        """Scrape latest headlines per ticker from Finviz quote pages."""
        items: List[Dict[str, object]] = []
        for ticker in tqdm(tickers, desc="finviz"):
            url = f"https://finviz.com/quote.ashx?t={ticker}&p=d"
            try:
                print(f"[finviz] fetching {url}")
                resp = self.session.get(url, timeout=20)
                if resp.status_code != 200:
                    print(f"[finviz] status {resp.status_code}, continue")
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                table = soup.select_one("table#news-table")
                if not table:
                    continue
                rows = table.select("tr")
                rank = 0
                for tr in rows:
                    a = tr.select_one("a")
                    if not a:
                        continue
                    title = a.get_text(" ", strip=True)
                    if len(title) < 10:
                        continue
                    source_url = a.get("href") or self._topic_search_url("finviz", title)
                    dt_text = tr.get_text(" ", strip=True)
                    raw_text = f"{ticker} {title} {dt_text}".strip()
                    items.append(
                        {
                            "platform": "finviz",
                            "topic": title,
                            "mentions": 0,
                            "rank": rank + 1,
                            "timestamp": now_iso(),
                            "raw_text": raw_text,
                            "source_url": source_url,
                        }
                    )
                    rank += 1
                    if rank >= per_ticker:
                        break
            except Exception as exc:
                print(f"[finviz] error for {ticker}: {exc}")
            finally:
                self._sleep_polite()
        print(f"[finviz] parsed {len(items)} items")
        return items

    def scrape_yahoo_finance_news(self, tickers: List[str], per_ticker: int = 8) -> List[Dict[str, object]]:
        """Scrape Yahoo Finance RSS headlines per ticker."""
        items: List[Dict[str, object]] = []
        for ticker in tqdm(tickers, desc="yahoo"):
            url = (
                "https://feeds.finance.yahoo.com/rss/2.0/headline?"
                f"s={ticker}&region=US&lang=en-US"
            )
            try:
                print(f"[yahoo] fetching {url}")
                resp = self.session.get(url, timeout=20)
                if resp.status_code != 200:
                    print(f"[yahoo] status {resp.status_code}, continue")
                    continue
                soup = BeautifulSoup(resp.text, "xml")
                rows = soup.find_all("item")
                rank = 0
                for item in rows:
                    title_tag = item.find("title")
                    link_tag = item.find("link")
                    date_tag = item.find("pubDate")
                    title = title_tag.get_text(strip=True) if title_tag else ""
                    if len(title) < 10:
                        continue
                    source_url = link_tag.get_text(strip=True) if link_tag else self._topic_search_url(
                        "yahoo", title
                    )
                    date_text = date_tag.get_text(strip=True) if date_tag else ""
                    raw_text = f"{ticker} {title} {date_text}".strip()
                    items.append(
                        {
                            "platform": "yahoo",
                            "topic": title,
                            "mentions": 0,
                            "rank": rank + 1,
                            "timestamp": now_iso(),
                            "raw_text": raw_text,
                            "source_url": source_url,
                        }
                    )
                    rank += 1
                    if rank >= per_ticker:
                        break
            except Exception as exc:
                print(f"[yahoo] error for {ticker}: {exc}")
            finally:
                self._sleep_polite()
        print(f"[yahoo] parsed {len(items)} items")
        return items

    def run_all_and_store(self) -> None:
        """Run all scrapers, compute heat scores, filter to stock-linked topics, and store."""
        conn = init_db(self.db_path)

        tickers = self._get_tickers()
        per_ticker = int(os.getenv("US_PER_TICKER", "8"))
        min_required = int(os.getenv("MIN_STOCK_TOPICS", "50"))

        all_items: List[Dict[str, object]] = []
        all_items.extend(self.scrape_finviz_news(tickers, per_ticker=per_ticker))
        all_items.extend(self.scrape_yahoo_finance_news(tickers, per_ticker=per_ticker))

        if not all_items:
            print("[run] no items collected")
            conn.close()
            return

        df = pd.DataFrame(all_items)

        # Deduplicate near-identical records by topic and source link.
        dedup_cols = [c for c in ["platform", "topic", "source_url"] if c in df.columns]
        if dedup_cols:
            before = len(df)
            df = df.drop_duplicates(subset=dedup_cols)
            print(f"[run] dedup: {before} -> {len(df)}")

        topic_to_codes = map_topics_to_stocks(df)
        if not topic_to_codes:
            print("[run] no topics matched stock mapping; nothing to store")
            conn.close()
            return

        before = len(df)
        df = df[df["topic"].isin(topic_to_codes.keys())].copy()
        print(f"[run] filtered topics with related stocks: {before} -> {len(df)}")

        if len(df) < min_required:
            print(f"[run] warning: only {len(df)} rows with related stocks (target {min_required})")

        df["mentions"] = pd.to_numeric(df.get("mentions", 0), errors="coerce").fillna(0).astype(int)
        raw_scores = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="scoring"):
            raw_scores.append(self._calc_heat_score(row.to_dict()))
        df["heat_score_raw"] = raw_scores
        df["heat_score"] = normalize_series(df["heat_score_raw"])

        bulk_insert_topics(conn, df)
        conn.close()
        print("[run] done")


if __name__ == "__main__":
    scraper = SocialScraper()
    scraper.run_all_and_store()
