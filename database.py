"""SQLite database helpers for the social topic dashboard."""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, Iterable

import pandas as pd


DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY,
    platform TEXT,
    topic TEXT,
    mentions INTEGER,
    rank INTEGER,
    timestamp TEXT,
    heat_score REAL,
    source_url TEXT,
    raw_text TEXT
);

CREATE TABLE IF NOT EXISTS clusters (
    cluster_id INTEGER PRIMARY KEY,
    cluster_name TEXT
);

CREATE TABLE IF NOT EXISTS topic_cluster (
    topic TEXT,
    cluster_id INTEGER
);

CREATE TABLE IF NOT EXISTS topic_stock_map (
    topic TEXT,
    stock_codes TEXT
);

CREATE TABLE IF NOT EXISTS topic_sentiment (
    cluster_id INTEGER PRIMARY KEY,
    sentiment_label TEXT,
    sentiment_score REAL,
    summary_text TEXT,
    timestamp TEXT,
    model TEXT
);
"""


def init_db(db_path: str = "social_topics.db") -> sqlite3.Connection:
    """Initialize the SQLite database and required tables.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        sqlite3.Connection: An open connection to the database.
    """
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    # Use executescript to safely run multiple CREATE statements.
    conn.executescript(DB_SCHEMA)
    # Add columns if DB was created before schema updates.
    cols = {row[1] for row in conn.execute("PRAGMA table_info(topics)")}
    if "source_url" not in cols:
        conn.execute("ALTER TABLE topics ADD COLUMN source_url TEXT")
        conn.commit()
        print("[db] migrated: added source_url column")
    if "raw_text" not in cols:
        conn.execute("ALTER TABLE topics ADD COLUMN raw_text TEXT")
        conn.commit()
        print("[db] migrated: added raw_text column")
    conn.commit()
    print(f"[db] initialized: {db_path}")
    return conn


def insert_topic_row(conn: sqlite3.Connection, row_dict: Dict[str, Any]) -> None:
    """Insert a single topic row into the topics table.

    Args:
        conn: Open sqlite3 connection.
        row_dict: Dict with keys platform, topic, mentions, rank, timestamp, heat_score.
    """
    sql = (
        "INSERT INTO topics (platform, topic, mentions, rank, timestamp, heat_score, source_url, raw_text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    )
    values = (
        row_dict.get("platform"),
        row_dict.get("topic"),
        int(row_dict.get("mentions", 0) or 0),
        row_dict.get("rank"),
        row_dict.get("timestamp"),
        float(row_dict.get("heat_score", 0.0) or 0.0),
        row_dict.get("source_url", ""),
        row_dict.get("raw_text", ""),
    )
    conn.execute(sql, values)
    conn.commit()
    print(f"[db] inserted topic: {row_dict.get('topic')}")


def bulk_insert_topics(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    """Insert multiple topic rows from a DataFrame.

    Args:
        conn: Open sqlite3 connection.
        df: DataFrame with columns platform, topic, mentions, rank, timestamp, heat_score.
    """
    if df.empty:
        print("[db] bulk insert: no rows")
        return

    if "source_url" not in df.columns:
        df = df.copy()
        df["source_url"] = ""
    if "raw_text" not in df.columns:
        df = df.copy()
        df["raw_text"] = ""
    cols = [
        "platform",
        "topic",
        "mentions",
        "rank",
        "timestamp",
        "heat_score",
        "source_url",
        "raw_text",
    ]
    rows = df[cols].to_dict("records")
    sql = (
        "INSERT INTO topics (platform, topic, mentions, rank, timestamp, heat_score, source_url, raw_text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    )
    params = [
        (
            r.get("platform"),
            r.get("topic"),
            int(r.get("mentions", 0) or 0),
            r.get("rank"),
            r.get("timestamp"),
            float(r.get("heat_score", 0.0) or 0.0),
            r.get("source_url", ""),
            r.get("raw_text", ""),
        )
        for r in rows
    ]
    conn.executemany(sql, params)
    conn.commit()
    print(f"[db] bulk inserted: {len(params)} rows")


def query_latest_topics(conn: sqlite3.Connection, limit: int = 200) -> pd.DataFrame:
    """Query latest topics ordered by timestamp descending.

    Args:
        conn: Open sqlite3 connection.
        limit: Number of rows to return.

    Returns:
        DataFrame with latest topics.
    """
    sql = "SELECT * FROM topics ORDER BY datetime(timestamp) DESC LIMIT ?"
    df = pd.read_sql_query(sql, conn, params=(limit,))
    print(f"[db] queried latest topics: {len(df)} rows")
    return df


def get_topic_timeseries(conn: sqlite3.Connection, topic: str) -> pd.DataFrame:
    """Get a time series of mentions and heat score for a topic.

    Args:
        conn: Open sqlite3 connection.
        topic: Topic string to filter.

    Returns:
        DataFrame with topic time series.
    """
    sql = (
        "SELECT topic, mentions, heat_score, timestamp "
        "FROM topics WHERE topic = ? ORDER BY datetime(timestamp) ASC"
    )
    df = pd.read_sql_query(sql, conn, params=(topic,))
    print(f"[db] timeseries for '{topic}': {len(df)} rows")
    return df


def upsert_topic_sentiments(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> None:
    """Upsert sentiment rows by cluster_id.

    Args:
        conn: Open sqlite3 connection.
        rows: Iterable of dicts with cluster_id, sentiment_label, sentiment_score, summary_text, timestamp, model.
    """
    sql = (
        "INSERT OR REPLACE INTO topic_sentiment "
        "(cluster_id, sentiment_label, sentiment_score, summary_text, timestamp, model) "
        "VALUES (?, ?, ?, ?, ?, ?)"
    )
    params = [
        (
            r.get("cluster_id"),
            r.get("sentiment_label"),
            float(r.get("sentiment_score", 0.0) or 0.0),
            r.get("summary_text", ""),
            r.get("timestamp", ""),
            r.get("model", ""),
        )
        for r in rows
    ]
    if not params:
        print("[db] upsert sentiments: no rows")
        return
    conn.executemany(sql, params)
    conn.commit()
    print(f"[db] upserted sentiments: {len(params)} rows")


def query_topic_sentiments(conn: sqlite3.Connection) -> pd.DataFrame:
    """Query topic sentiment table."""
    sql = "SELECT * FROM topic_sentiment ORDER BY datetime(timestamp) DESC"
    df = pd.read_sql_query(sql, conn)
    print(f"[db] queried topic sentiments: {len(df)} rows")
    return df
