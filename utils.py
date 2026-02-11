"""Utility helpers for text cleaning, normalization, and timing."""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Iterable

import pandas as pd
from tqdm import tqdm


def normalize_series(s: pd.Series) -> pd.Series:
    """Normalize a pandas Series to 0..100.

    Args:
        s: Numeric Series.

    Returns:
        Series scaled to 0..100.
    """
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    min_v = float(s.min())
    max_v = float(s.max())
    if max_v - min_v == 0:
        return pd.Series([0.0 for _ in s], index=s.index)
    return (s - min_v) / (max_v - min_v) * 100.0


def clean_text(s: str) -> str:
    """Clean and normalize text for modeling.

    Args:
        s: Input string.

    Returns:
        Cleaned string.
    """
    if not s:
        return ""
    s = s.strip().lower()
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def safe_sleep(seconds: float) -> None:
    """Sleep with a progress bar.

    Args:
        seconds: Number of seconds to sleep.
    """
    if seconds <= 0:
        return
    steps = max(1, int(seconds * 10))
    for _ in tqdm(range(steps), desc="polite-sleep", leave=False):
        time.sleep(seconds / steps)


def now_iso() -> str:
    """Get current timestamp in ISO format (seconds precision)."""
    return datetime.now().isoformat(timespec="seconds")
