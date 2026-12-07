"""Deterministic, test-only provider snapshots for offline pipeline tests."""

from datetime import datetime, timedelta, timezone

import stage4_recommendation


def sample_research_snapshot():
    today = datetime.now(timezone.utc).date()
    prices = {}
    fundamentals = {}
    news = {}

    for instrument in stage4_recommendation.load_instruments():
        if instrument.get("kind") != "stock":
            continue
        ticker = instrument["ticker"]
        history = []
        for day in range(100):
            close = 100.0 + day * 0.08 + ((day % 7) - 3) * 0.04
            history.append({
                "date": (today - timedelta(days=99 - day)).isoformat(),
                "close": close,
                "volume": 1_000_000 + day,
            })
        prices[ticker] = {
            "status": "ok",
            "price": history[-1]["close"],
            "currency": "INR",
            "last_price_date": today.isoformat(),
            "freshness": "latest available",
            "age_days": 0,
            "history": history,
            "source": {
                "name": "Test fixture (not production data)",
                "url": "https://example.test/prices",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        fundamentals[ticker] = {
            "status": "ok",
            "metrics": {
                "revenueGrowth": 0.12,
                "earningsGrowth": 0.10,
                "profitMargins": 0.18,
                "returnOnEquity": 0.14,
                "trailingPE": 22.0,
                "priceToBook": 3.0,
                "totalDebt": 10_000_000.0,
                "totalCash": 20_000_000.0,
                "marketCap": 500_000_000.0,
                "beta": 0.6,
                "dividendYield": 0.02,
            },
            "statements": {},
            "source": {
                "name": "Test fixture (not production data)",
                "url": "https://example.test/fundamentals",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        news[ticker] = [{
            "title": f"{instrument['name']} reports strong growth",
            "url": "https://example.test/news",
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "source_name": "Test fixture",
            "sentiment": 0.5,
        }]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prices": prices,
        "fundamentals": fundamentals,
        "news": news,
        "local_ai_analysis": {},
        "macro_news": [{
            "title": "India economy sees positive growth",
            "url": "https://example.test/macro",
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "source_name": "Test fixture",
            "sentiment": 0.5,
        }],
        "coverage_notes": ["Deterministic test data; never used in production."],
        "sources": [],
    }
