"""Analysis utilities: heat scoring, clustering, and topic-stock mapping."""

from __future__ import annotations

import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from database import init_db, query_latest_topics, upsert_topic_sentiments
from utils import clean_text, normalize_series, now_iso


load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

PLATFORM_WEIGHTS = {
    "finviz": 1.3,
    "yahoo": 1.2,
}


DEFAULT_THEME_MAP = {
    "ai_semiconductors": {
        "keywords": ["ai", "chip", "gpu", "semiconductor", "datacenter", "inference"],
        "stocks": ["NVDA", "AMD", "AVGO", "QCOM", "INTC"],
    },
    "cloud_software": {
        "keywords": ["cloud", "saas", "enterprise software", "subscription", "azure", "aws"],
        "stocks": ["MSFT", "AMZN", "CRM", "ADBE", "NOW"],
    },
    "ev_energy": {
        "keywords": ["ev", "electric vehicle", "battery", "charging", "energy storage"],
        "stocks": ["TSLA", "RIVN", "F", "GM", "ENPH"],
    },
    "banks_finance": {
        "keywords": ["bank", "lending", "credit", "interest rate", "deposit", "fed"],
        "stocks": ["JPM", "BAC", "GS", "C", "WFC"],
    },
    "healthcare_biotech": {
        "keywords": ["drug", "fda", "biotech", "clinical", "therapy", "pharma"],
        "stocks": ["LLY", "JNJ", "PFE", "MRK", "ABBV"],
    },
    "consumer_retail": {
        "keywords": ["retail", "consumer", "ecommerce", "shopping", "holiday sales"],
        "stocks": ["AMZN", "WMT", "COST", "TGT", "HD"],
    },
    "energy_oil": {
        "keywords": ["oil", "gas", "crude", "refinery", "opec", "lng"],
        "stocks": ["XOM", "CVX", "COP", "SLB", "EOG"],
    },
    "media_streaming": {
        "keywords": ["streaming", "ad revenue", "subscriber", "media", "content"],
        "stocks": ["NFLX", "DIS", "ROKU", "WBD", "PARA"],
    },
    "industrial_aerospace": {
        "keywords": ["aerospace", "defense", "airline", "manufacturing", "aviation"],
        "stocks": ["BA", "GE", "CAT", "LMT", "RTX"],
    },
    "index_etf": {
        "keywords": ["sp500", "nasdaq", "dow", "index", "etf", "fund flows"],
        "stocks": ["SPY", "QQQ", "DIA", "IWM", "VTI"],
    },
}


def compute_heat_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized heat scores for topics.

    Args:
        df: DataFrame containing platform, rank, mentions, and topic.

    Returns:
        DataFrame with normalized heat_score column.
    """
    if df.empty:
        return df
    df = df.copy()
    df["mentions"] = pd.to_numeric(df.get("mentions", 0), errors="coerce").fillna(0)

    def _headline_score(text: str) -> float:
        text = clean_text(text)
        return min(len(text), 60) / 10.0 if text else 0.0

    raw = []
    for _, row in df.iterrows():
        platform = str(row.get("platform", "")).lower()
        rank = row.get("rank")
        mentions = int(row.get("mentions", 0) or 0)
        platform_weight = PLATFORM_WEIGHTS.get(platform, 1.0)
        rank_score = (100 - int(rank)) if isinstance(rank, int) else 0
        raw_score = platform_weight * rank_score + math.log(mentions + 1) + _headline_score(
            str(row.get("topic", ""))
        )
        raw.append(raw_score)

    df["heat_score_raw"] = raw
    df["heat_score"] = normalize_series(df["heat_score_raw"])
    return df


def cluster_topics(
    df: pd.DataFrame, n_clusters: int = 25
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Cluster topics using TF-IDF and KMeans/Agglomerative clustering.

    Args:
        df: DataFrame with topic column.
        n_clusters: Target number of clusters.

    Returns:
        (topic_to_cluster_id, cluster_id_to_name)
    """
    topics = [t for t in df.get("topic", []).dropna().unique() if str(t).strip()]
    if len(topics) < 2:
        return {}, {}

    def tokenizer(text: str) -> List[str]:
        # English-first tokenization for Wall Street headlines, with CN fallback support.
        return re.findall(r"[a-zA-Z]{2,}|[\u4e00-\u9fff]+|\d+(?:\.\d+)?", text.lower())

    corpus = []
    for t in topics:
        tokens = tokenizer(clean_text(str(t)))
        tokens = [tok for tok in tokens if tok.strip()]
        corpus.append(" ".join(tokens) if tokens else clean_text(str(t)))

    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, min_df=1, max_df=0.95)
    X = vectorizer.fit_transform(corpus)
    terms = np.array(vectorizer.get_feature_names_out())

    n_clusters = min(n_clusters, len(topics))
    if len(topics) < 10:
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X.toarray())
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(X)

    topic_to_cluster = {topic: int(label) for topic, label in zip(topics, labels)}

    cluster_name_map: Dict[int, str] = {}
    for cid in range(n_clusters):
        idxs = [i for i, label in enumerate(labels) if label == cid]
        if not idxs:
            cluster_name_map[cid] = f"cluster-{cid}"
            continue
        mean_vec = np.asarray(X[idxs].mean(axis=0)).ravel()
        top_idx = mean_vec.argsort()[-5:][::-1]
        top_terms = [t for t in terms[top_idx] if t]
        cluster_name_map[cid] = " ".join(top_terms) if top_terms else f"cluster-{cid}"

    return topic_to_cluster, cluster_name_map


def map_topics_to_stocks(
    df: pd.DataFrame, mapping_dict: Dict[str, Dict[str, List[str]]] | None = None
) -> Dict[str, List[str]]:
    """Map topics to stock codes using keyword matching.

    Args:
        df: DataFrame with topic column.
        mapping_dict: Optional custom mapping {theme: {keywords:[], stocks:[]}}.

    Returns:
        Dict of topic -> list of stock codes.
    """
    mapping = mapping_dict or DEFAULT_THEME_MAP
    topic_to_codes: Dict[str, List[str]] = {}
    allowed_tickers = {
        ticker.upper()
        for info in mapping.values()
        for ticker in info.get("stocks", [])
        if isinstance(ticker, str) and ticker.strip()
    }
    env_tickers = os.getenv("US_TICKERS", "")
    if env_tickers:
        for ticker in env_tickers.split(","):
            ticker = ticker.strip().upper()
            if ticker:
                allowed_tickers.add(ticker)

    def _extract_codes(text: str) -> List[str]:
        if not text:
            return []
        hits = set()
        # US tickers like AAPL, BRK.B and $TSLA.
        for match in re.finditer(r"\$?([A-Z]{1,5}(?:\.[A-Z])?)\b", text.upper()):
            ticker = match.group(1)
            if ticker in allowed_tickers:
                hits.add(ticker)
        return list(hits)

    for _, row in df.dropna(subset=["topic"]).iterrows():
        topic_str = str(row.get("topic", ""))
        raw_text = str(row.get("raw_text", "")) if "raw_text" in df.columns else ""
        combined = f"{topic_str} {raw_text}".strip()
        combined_lower = combined.lower()
        codes = set()
        for info in mapping.values():
            keywords = info.get("keywords", [])
            stocks = info.get("stocks", [])
            if any(k.lower() in combined_lower for k in keywords):
                codes.update(stocks)
        for code in _extract_codes(combined):
            codes.add(code)
        if codes:
            existing = topic_to_codes.get(topic_str, [])
            merged = sorted(set(existing) | codes)
            topic_to_codes[topic_str] = merged
    return topic_to_codes


def detect_fast_growers(df: pd.DataFrame, lookback_hours: int = 3) -> pd.DataFrame:
    """Detect fast-growing topics based on mentions growth.

    Args:
        df: DataFrame with topic, mentions, timestamp.
        lookback_hours: Lookback window for growth rate.

    Returns:
        DataFrame with topic, growth_rate, spike_flag.
    """
    if df.empty:
        return pd.DataFrame(columns=["topic", "growth_rate", "spike_flag"])

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    results = []
    for topic, group in df.groupby("topic"):
        group = group.sort_values("timestamp")
        latest_time = group["timestamp"].iloc[-1]
        latest_mentions = group[group["timestamp"] == latest_time]["mentions"].mean()
        window_start = latest_time - pd.Timedelta(hours=lookback_hours)
        prior = group[(group["timestamp"] < latest_time) & (group["timestamp"] >= window_start)]
        prior_mean = prior["mentions"].mean() if not prior.empty else 0.0
        growth_rate = (latest_mentions - prior_mean) / max(prior_mean, 1.0)
        spike_flag = bool(growth_rate >= 1.0 and latest_mentions >= max(5, prior_mean))
        results.append(
            {
                "topic": topic,
                "growth_rate": float(growth_rate),
                "spike_flag": spike_flag,
            }
        )

    return pd.DataFrame(results)


def _write_clusters_to_db(
    conn: sqlite3.Connection,
    topic_to_cluster: Dict[str, int],
    cluster_name_map: Dict[int, str],
) -> None:
    conn.execute("DELETE FROM clusters")
    conn.execute("DELETE FROM topic_cluster")

    cluster_rows = [(cid, name) for cid, name in cluster_name_map.items()]
    topic_rows = [(topic, cid) for topic, cid in topic_to_cluster.items()]

    conn.executemany("INSERT INTO clusters (cluster_id, cluster_name) VALUES (?, ?)", cluster_rows)
    conn.executemany("INSERT INTO topic_cluster (topic, cluster_id) VALUES (?, ?)", topic_rows)
    conn.commit()
    print(f"[db] wrote {len(cluster_rows)} clusters and {len(topic_rows)} topic_cluster rows")


def _write_topic_stock_map(conn: sqlite3.Connection, topic_to_codes: Dict[str, List[str]]) -> None:
    conn.execute("DELETE FROM topic_stock_map")
    rows = [(topic, ",".join(codes)) for topic, codes in topic_to_codes.items()]
    conn.executemany("INSERT INTO topic_stock_map (topic, stock_codes) VALUES (?, ?)", rows)
    conn.commit()
    print(f"[db] wrote {len(rows)} topic_stock_map rows")


def _collect_cluster_texts(
    df: pd.DataFrame, topic_to_cluster: Dict[str, int], max_texts: int = 200
) -> Dict[int, List[str]]:
    if df.empty or not topic_to_cluster:
        return {}
    tmp = df.copy()
    tmp["cluster_id"] = tmp["topic"].map(topic_to_cluster)
    tmp = tmp.dropna(subset=["cluster_id"])
    tmp["cluster_id"] = tmp["cluster_id"].astype(int)
    tmp["text"] = (
        tmp.get("raw_text", "").fillna("").astype(str) + " " + tmp.get("topic", "").fillna("").astype(str)
    ).str.strip()

    cluster_texts: Dict[int, List[str]] = {}
    for cid, group in tmp.groupby("cluster_id"):
        texts = []
        seen = set()
        for t in group["text"].tolist():
            t = (t or "").strip()
            if not t or t in seen:
                continue
            texts.append(t)
            seen.add(t)
            if len(texts) >= max_texts:
                break
        if texts:
            cluster_texts[int(cid)] = texts
    return cluster_texts


def _select_top_clusters(
    df: pd.DataFrame, topic_to_cluster: Dict[str, int], max_clusters: int
) -> List[int]:
    if df.empty or not topic_to_cluster:
        return []
    tmp = df.copy()
    tmp["cluster_id"] = tmp["topic"].map(topic_to_cluster)
    tmp = tmp.dropna(subset=["cluster_id"])
    tmp["cluster_id"] = tmp["cluster_id"].astype(int)
    scores = tmp.groupby("cluster_id")["heat_score"].mean().sort_values(ascending=False)
    return [int(c) for c in scores.head(max_clusters).index.tolist()]


def compute_cluster_sentiments(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    topic_to_cluster: Dict[str, int],
    max_clusters: int = 10,
    max_texts: int = 200,
) -> None:
    """Compute sentiment summaries for top clusters and store to DB."""
    try:
        from sentiment import analyze_topic_sentiment
    except Exception as exc:
        print(f"[sentiment] unavailable: {exc}")
        return

    cluster_texts = _collect_cluster_texts(df, topic_to_cluster, max_texts=max_texts)
    top_clusters = _select_top_clusters(df, topic_to_cluster, max_clusters=max_clusters)
    if not top_clusters:
        print("[sentiment] no clusters to analyze")
        return

    rows = []
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    for cid in top_clusters:
        texts = cluster_texts.get(cid, [])
        if len(texts) < 3:
            continue
        result = analyze_topic_sentiment(texts, model=model)
        rows.append(
            {
                "cluster_id": cid,
                "sentiment_label": result.get("sentiment_label", "neutral"),
                "sentiment_score": result.get("sentiment_score", 0.0),
                "summary_text": result.get("summary_text", ""),
                "timestamp": now_iso(),
                "model": model,
            }
        )

    upsert_topic_sentiments(conn, rows)


if __name__ == "__main__":
    conn = init_db()
    df = query_latest_topics(conn, limit=2000)
    if df.empty:
        print("[analyze] no topics in database")
    else:
        df = compute_heat_scores(df)
        topic_to_cluster, cluster_name_map = cluster_topics(df, n_clusters=25)
        _write_clusters_to_db(conn, topic_to_cluster, cluster_name_map)

        topic_to_codes = map_topics_to_stocks(df)
        _write_topic_stock_map(conn, topic_to_codes)

        if os.getenv("ENABLE_SENTIMENT", "").lower() in {"1", "true", "yes"}:
            max_clusters = int(os.getenv("SENTIMENT_MAX_CLUSTERS", "10"))
            max_texts = int(os.getenv("SENTIMENT_MAX_TEXTS", "200"))
            compute_cluster_sentiments(
                conn,
                df,
                topic_to_cluster,
                max_clusters=max_clusters,
                max_texts=max_texts,
            )
        else:
            print("[sentiment] disabled (set ENABLE_SENTIMENT=1 to run)")

        top = df.sort_values("heat_score", ascending=False).head(20)
        print("\nTop 20 topics:")
        print(top[["platform", "topic", "heat_score"]].to_string(index=False))

    conn.close()
