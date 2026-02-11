"""Sentiment analysis helpers using the OpenAI Python SDK."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List


def analyze_topic_sentiment(
    texts: List[str],
    model: str | None = None,
    max_input_tokens: int = 6000,
) -> Dict[str, object]:
    """Analyze sentiment for a single topic cluster using OpenAI.

    Args:
        texts: List of post/announcement texts for one topic cluster.
        model: OpenAI model name. If None, uses OPENAI_MODEL or a default.
        max_input_tokens: Approximate token budget per chunk.

    Returns:
        Dict with keys: sentiment_label, sentiment_score, summary_text
    """
    if not texts:
        return {
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
            "summary_text": "No input texts provided.",
        }

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
            "summary_text": "OPENAI_API_KEY not set.",
        }

    try:
        from openai import OpenAI
    except Exception as exc:
        return {
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
            "summary_text": f"OpenAI SDK not available: {exc}",
        }

    client = OpenAI()
    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def _estimate_tokens(s: str) -> int:
        # Rough heuristic: ~4 chars per token for mixed-language text
        return max(1, math.ceil(len(s) / 4))

    def _chunk_texts(items: List[str], max_tokens: int) -> List[List[str]]:
        chunks: List[List[str]] = []
        current: List[str] = []
        current_tokens = 0
        for t in items:
            t = (t or "").strip()
            if not t:
                continue
            tok = _estimate_tokens(t)
            if current and current_tokens + tok > max_tokens:
                chunks.append(current)
                current = [t]
                current_tokens = tok
            else:
                current.append(t)
                current_tokens += tok
        if current:
            chunks.append(current)
        return chunks or [[]]

    def _extract_json(text: str) -> str:
        match = re.search(r"\{.*\}", text, flags=re.S)
        return match.group(0) if match else ""

    def _call_api(chunk: List[str]) -> Dict[str, object]:
        prompt = (
            "You are a sentiment analyst.\n"
            "Given the following posts for ONE topic cluster, do ALL of the following:\n"
            "1) Classify overall sentiment as positive, negative, or neutral.\n"
            "2) Provide a short explanation of what people are talking about and why the sentiment is that way.\n"
            "3) Return a sentiment score between -1 and +1.\n"
            "Return ONLY valid JSON with keys:\n"
            '  "sentiment_label", "sentiment_score", "summary_text"\n'
            "Keep summary_text to 1-2 sentences.\n\n"
            "Posts:\n"
            + "\n".join(f"- {t}" for t in chunk)
        )
        try:
            resp = client.responses.create(
                model=model,
                input=prompt,
                temperature=0,
            )
            raw = resp.output_text or ""
            json_str = _extract_json(raw) or raw
            data = json.loads(json_str)

            label = str(data.get("sentiment_label", "neutral")).lower()
            if label not in {"positive", "negative", "neutral"}:
                label = "neutral"

            score = float(data.get("sentiment_score", 0.0))
            score = max(-1.0, min(1.0, score))

            summary = str(data.get("summary_text", "")).strip() or "No summary."
            return {
                "sentiment_label": label,
                "sentiment_score": score,
                "summary_text": summary,
            }
        except Exception as exc:
            return {
                "sentiment_label": "neutral",
                "sentiment_score": 0.0,
                "summary_text": f"API error: {exc}",
            }

    # Chunking + aggregation
    chunks = _chunk_texts(texts, max_input_tokens)
    results = [_call_api(chunk) for chunk in chunks]

    avg_score = sum(r["sentiment_score"] for r in results) / max(len(results), 1)
    if avg_score > 0.1:
        final_label = "positive"
    elif avg_score < -0.1:
        final_label = "negative"
    else:
        final_label = "neutral"

    combined_summary = "；".join(r["summary_text"] for r in results if r["summary_text"])
    combined_summary = combined_summary[:800]

    return {
        "sentiment_label": final_label,
        "sentiment_score": float(max(-1.0, min(1.0, avg_score))),
        "summary_text": combined_summary or "No summary.",
    }
