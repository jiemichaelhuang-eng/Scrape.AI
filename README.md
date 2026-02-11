# social-topic-dashboard-no-vpn

US market news hot-topic heatmap and Streamlit dashboard.

## Sources
- Finviz quote news tables (public HTML)
- Yahoo Finance RSS headlines (public XML)

## Requirements
- Python 3.9+
- `sqlite3` is built into Python (no extra install needed)

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Initialize DB
```bash
python3 -c "from database import init_db; init_db()"
```

## Run One Scrape Pass
```bash
python3 scraper.py
```

## Analyze, Cluster, and (Optional) Sentiment
```bash
python3 analyze.py
```

To enable sentiment summaries, set `OPENAI_API_KEY` in `.env` (already created)
and keep `ENABLE_SENTIMENT=1`, then run the same command.

## Optional Scrape Config (.env)
```bash
US_TICKERS=AAPL,MSFT,NVDA,AMZN,GOOGL
US_PER_TICKER=8
MIN_STOCK_TOPICS=50
```

## Launch Dashboard
```bash
streamlit run dashboard.py
```

## CLI Test Commands (Quick Checks)
```bash
python -c "from database import init_db; init_db()"
python scraper.py
python analyze.py
streamlit run dashboard.py
```

## Notes & Safety
- Only public pages are used. No login or private API keys required for scraping.
- Polite scraping is enforced (1–3s delays + request headers).
- Please respect each site’s ToS and robots.txt.
