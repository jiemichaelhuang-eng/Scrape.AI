"""Streamlit dashboard for Wall Street topic heatmap."""

from __future__ import annotations

import sqlite3
from typing import Dict, List, Tuple
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st


st.set_page_config(page_title="社交热点仪表盘（无需 VPN）", layout="wide")


@st.cache_data(ttl=60)
def load_latest_topics(db_path: str, limit: int = 2000) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT * FROM topics ORDER BY datetime(timestamp) DESC LIMIT ?", conn, params=(limit,)
    )
    conn.close()
    return df


@st.cache_data(ttl=300)
def load_topic_stock_map(db_path: str) -> Dict[str, str]:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM topic_stock_map", conn)
    conn.close()
    return {row["topic"]: row["stock_codes"] for _, row in df.iterrows()}


@st.cache_data(ttl=300)
def load_topic_sentiment(db_path: str) -> pd.DataFrame:
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query("SELECT * FROM topic_sentiment", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_clusters(db_path: str) -> pd.DataFrame:
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query("SELECT * FROM clusters", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()




def fetch_stock_snapshot(codes: List[str]) -> pd.DataFrame:
    """Fetch simple stock snapshot from Yahoo Finance quote endpoint.

    Returns empty DataFrame if requests are blocked.
    """
    if not codes:
        return pd.DataFrame()
    symbols = [c.strip().upper() for c in codes if c.strip()]
    if not symbols:
        return pd.DataFrame()

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        url = "https://query1.finance.yahoo.com/v7/finance/quote"
        resp = requests.get(url, params={"symbols": ",".join(symbols)}, headers=headers, timeout=12)
        if resp.status_code != 200:
            return pd.DataFrame()
        result = resp.json().get("quoteResponse", {}).get("result", [])
        rows = []
        for item in result:
            rows.append(
                {
                    "code": item.get("symbol", ""),
                    "name": item.get("shortName", "") or item.get("longName", ""),
                    "price": item.get("regularMarketPrice", ""),
                    "change": item.get("regularMarketChange", ""),
                    "change_pct": item.get("regularMarketChangePercent", ""),
                }
            )
        return pd.DataFrame(rows)
    except Exception as exc:
        st.warning(f"Stock snapshot blocked or failed: {exc}")
        return pd.DataFrame()


def compute_burst_metrics(
    df: pd.DataFrame, recent_hours: int = 3, window_hours: int = 24
) -> pd.DataFrame:
    """Compute burst metrics per topic based on mentions volume."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "topic",
                "recent_mentions",
                "window_mentions",
                "prior_mentions",
                "burst_index",
                "growth_rate",
                "first_seen",
            ]
        )

    now = pd.Timestamp.now()
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    window_start = now - pd.Timedelta(hours=window_hours)
    recent_start = now - pd.Timedelta(hours=recent_hours)
    window_df = df[df["timestamp"] >= window_start]

    agg = window_df.groupby("topic").agg(
        window_mentions=("mentions", "sum"),
        first_seen=("timestamp", "min"),
    )

    recent = window_df[window_df["timestamp"] >= recent_start].groupby("topic")[
        "mentions"
    ].sum()
    agg["recent_mentions"] = recent
    agg["recent_mentions"] = agg["recent_mentions"].fillna(0)

    agg["prior_mentions"] = (agg["window_mentions"] - agg["recent_mentions"]).clip(lower=0)
    agg["burst_index"] = agg["recent_mentions"] / (agg["prior_mentions"].replace(0, 1))
    agg["growth_rate"] = (
        (agg["recent_mentions"] - agg["prior_mentions"])
        / (agg["prior_mentions"].replace(0, 1))
    )

    return agg.reset_index()


def assign_lifecycle_label(row: pd.Series) -> str:
    """Assign a lifecycle label for a topic based on growth and recency."""
    now = pd.Timestamp.now()
    first_seen = row.get("first_seen")
    recent_mentions = float(row.get("recent_mentions", 0))
    window_mentions = float(row.get("window_mentions", 0))
    growth_rate = float(row.get("growth_rate", 0))

    if pd.notna(first_seen) and first_seen >= now - pd.Timedelta(hours=3):
        return "🆕 新出现"
    if growth_rate >= 1.0 and recent_mentions >= 5:
        return "📈 上升中"
    if growth_rate <= -0.5 and recent_mentions <= 5:
        return "📉 降温中"
    if -0.2 <= growth_rate <= 0.2 and window_mentions >= 20:
        return "🔥 高位震荡"
    return "➡️ 平稳"


def platform_diffusion(df: pd.DataFrame, topic: str, hours: int) -> pd.DataFrame:
    """Compute platform diffusion stats for a topic."""
    if df.empty:
        return pd.DataFrame(columns=["platform", "mentions", "first_seen", "last_seen"])
    now = pd.Timestamp.now()
    cutoff = now - pd.Timedelta(hours=hours)
    tmp = df[df["topic"] == topic].copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
    tmp = tmp.dropna(subset=["timestamp"])
    tmp = tmp[tmp["timestamp"] >= cutoff]
    if tmp.empty:
        return pd.DataFrame(columns=["platform", "mentions", "first_seen", "last_seen"])
    out = (
        tmp.groupby("platform")
        .agg(
            mentions=("mentions", "sum"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
        )
        .reset_index()
        .sort_values("mentions", ascending=False)
    )
    return out


def build_fallback_url(platform: str, topic: str) -> str:
    q = quote(topic)
    platform = (platform or "").lower()
    if platform == "finviz":
        return f"https://finviz.com/search.ashx?p={q}"
    if platform == "yahoo":
        return f"https://finance.yahoo.com/lookup?s={q}"
    return ""


st.title("华尔街新闻热点热力图")

with st.sidebar:
    st.header("筛选条件")
    db_path = st.text_input("数据库路径", value="social_topics.db")
    max_rows = st.number_input("最大行数", min_value=200, max_value=10000, value=2000, step=100)
    hours = st.slider("时间范围（小时）", min_value=1, max_value=72, value=12, step=1)
    min_heat = st.slider("最低热度", min_value=0, max_value=100, value=0, step=1)

try:
    df = load_latest_topics(db_path, limit=int(max_rows))
except Exception as exc:
    st.error(f"Failed to read DB: {exc}")
    st.stop()

if df.empty:
    st.info("No data yet. Run `python scraper.py` first.")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
now = pd.Timestamp.now()
cutoff = now - pd.Timedelta(hours=hours)

platforms = sorted(df["platform"].dropna().unique().tolist())
platform_filter = st.sidebar.multiselect("平台", platforms, default=platforms)

filtered = df[df["timestamp"] >= cutoff]
if platform_filter:
    filtered = filtered[filtered["platform"].isin(platform_filter)]
filtered = filtered[filtered["heat_score"] >= min_heat]

if filtered.empty:
    st.warning("No data after filters.")
    st.stop()

burst_df = compute_burst_metrics(filtered, recent_hours=3, window_hours=24)
burst_df["lifecycle"] = burst_df.apply(assign_lifecycle_label, axis=1)

# Latest snapshot per topic
latest = filtered.sort_values("timestamp").groupby("topic").tail(1)
platforms_by_topic = (
    filtered.groupby("topic")["platform"].apply(lambda x: ",".join(sorted(set(x))))
)
stock_map = load_topic_stock_map(db_path)

latest = latest.merge(burst_df[["topic", "growth_rate", "burst_index", "lifecycle"]], on="topic", how="left")
latest["platforms"] = latest["topic"].map(platforms_by_topic)
latest["related_stocks"] = latest["topic"].map(stock_map).fillna("")
if "source_url" not in latest.columns:
    latest["source_url"] = ""
def _resolve_source_url(row: pd.Series) -> str:
    src = row.get("source_url")
    if not src or pd.isna(src):
        return build_fallback_url(row.get("platform", ""), row.get("topic", ""))
    return str(src)

latest["source_url"] = latest.apply(_resolve_source_url, axis=1)
latest = latest.sort_values("heat_score", ascending=False)

st.subheader("热点榜单")
display_df = latest[
    ["topic", "heat_score", "growth_rate", "burst_index", "lifecycle", "platforms", "related_stocks", "source_url"]
].reset_index(drop=True)
st.dataframe(
    display_df,
    use_container_width=True,
    column_config={
        "topic": "话题",
        "heat_score": "热度",
        "growth_rate": "增长率",
        "burst_index": "爆发指数",
        "lifecycle": "生命周期",
        "platforms": "平台",
        "related_stocks": "关联股票",
        "source_url": st.column_config.LinkColumn("来源链接", display_text="打开"),
    },
)

st.subheader("新晋热点（过去 3 小时）")
emerging = burst_df.copy()
emerging = emerging[emerging["recent_mentions"] >= 5]
emerging = emerging.sort_values("burst_index", ascending=False).head(30)
st.dataframe(
    emerging[
        ["topic", "recent_mentions", "prior_mentions", "burst_index", "lifecycle"]
    ].reset_index(drop=True),
    use_container_width=True,
    column_config={
        "topic": "话题",
        "recent_mentions": "近 3 小时讨论量",
        "prior_mentions": "此前 24 小时",
        "burst_index": "爆发指数",
        "lifecycle": "生命周期",
    },
)

st.subheader("话题情绪摘要")
sentiment_df = load_topic_sentiment(db_path)
if sentiment_df.empty:
    st.info("尚未生成情绪摘要。运行 `ENABLE_SENTIMENT=1 python analyze.py`。")
else:
    clusters = load_clusters(db_path)
    cluster_map = {row["cluster_id"]: row["cluster_name"] for _, row in clusters.iterrows()}
    sentiment_df["cluster_name"] = sentiment_df["cluster_id"].map(cluster_map).fillna("")
    sentiment_df = sentiment_df.sort_values("timestamp", ascending=False)
    st.dataframe(
        sentiment_df[
            ["cluster_id", "cluster_name", "sentiment_label", "sentiment_score", "summary_text", "timestamp"]
        ].reset_index(drop=True),
        use_container_width=True,
        column_config={
            "cluster_id": "簇ID",
            "cluster_name": "簇关键词",
            "sentiment_label": "情绪标签",
            "sentiment_score": "情绪分数",
            "summary_text": "摘要",
            "timestamp": "时间",
        },
    )

st.subheader("平台扩散对比")
selected_topic = st.selectbox("选择话题", latest["topic"].tolist())
if selected_topic:
    diffusion = platform_diffusion(filtered, selected_topic, hours=hours)
    if diffusion.empty:
        st.info("该话题在当前时间范围内暂无平台数据。")
    else:
        st.dataframe(
            diffusion,
            use_container_width=True,
            column_config={
                "platform": "平台",
                "mentions": "讨论量",
                "first_seen": "最早出现",
                "last_seen": "最新出现",
            },
        )

    codes = stock_map.get(selected_topic, "")
    codes_list = [c for c in codes.split(",") if c]
    if codes_list:
        st.markdown("**关联股票**")
        snapshot = fetch_stock_snapshot(codes_list)
        if not snapshot.empty:
            st.dataframe(snapshot, use_container_width=True)
        else:
            st.info("Stock snapshot unavailable (blocked or rate-limited).")
    else:
        st.info("No mapped stocks for this topic.")

csv = filtered.to_csv(index=False)
st.download_button("导出 CSV", csv, file_name="topics.csv", mime="text/csv")
