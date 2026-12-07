"""
stage4_recommendation.py - InvestXplain Stage 4: instrument selection
and recommendation (core engine).

Inputs : Stage 3 allocation percentages + Stage 2 risk category
         + User Profile + current provider research snapshot.
Output : ranked, explained instruments with dated evidence and source
         references. Only assets with sufficient current free-source data
         are eligible; unsupported types are explicitly left unranked.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import research_data as research_provider

RISK_LABELS: List[str] = ["Conservative", "Moderate", "Aggressive"]

# ---------------------------------------------------------------------------
# Scoring weights - base tunable place for Stage 4 scoring.
# Sub-scores normalized to [0,1] before combining.
# ---------------------------------------------------------------------------
SCORE_WEIGHTS: Dict[str, float] = {
    "fundamentals": 0.28,
    "valuation": 0.16,
    "momentum": 0.16,
    "news": 0.12,
    "stability": 0.16,
    "suitability": 0.12,
}

EQUITY_BUCKET = "equity"
DEBT_BUCKET = "debt"
BUCKETS = [EQUITY_BUCKET, DEBT_BUCKET]


DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "instruments.csv")


def load_instruments() -> List[Dict[str, Any]]:
    """Return instrument identifiers; financial metrics come only from research providers."""
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Instrument directory is missing: {DATA_FILE}")
    rows = _read_csv_universe(DATA_FILE)
    allowed_fields = {
        "ticker", "name", "kind", "bucket", "sector", "category",
    }
    return [
        {key: value for key, value in row.items() if key in allowed_fields}
        for row in rows
    ]


def _read_csv_universe(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                k: (float(v) if v not in ("", None) and k not in (
                    "ticker", "name", "sector", "category", "credit_rating", "bucket", "kind"
                ) else v) for k, v in r.items()
            })
    return rows


# ---------------------------------------------------------------------------
# Risk limits applied to provider-reported beta and observed price volatility.
# ---------------------------------------------------------------------------
FILTER_RULES: Dict[str, Dict[str, Any]] = {
    "Conservative": {
        "max_beta_stock": 0.9,
        "max_vol_stock": 22.0,
    },
    "Moderate": {
        "max_beta_stock": 1.2,
        "max_vol_stock": 26.0,
    },
    "Aggressive": {
        "max_beta_stock": 1.8,
        "max_vol_stock": 36.0,
    },
}

def filterCandidates(assetClass: str, riskCategory: str) -> list:
    """Return identifiers for a supported asset class without using static metrics."""
    if riskCategory not in FILTER_RULES:
        raise ValueError(f"Unknown risk category: {riskCategory}")
    if assetClass not in BUCKETS:
        raise ValueError(f"Unknown asset class: {assetClass}")
    bucket = EQUITY_BUCKET if assetClass == EQUITY_BUCKET else DEBT_BUCKET
    if bucket == DEBT_BUCKET:
        return []
    return [item for item in load_instruments() if item.get("kind") == "stock"]


# ---------------------------------------------------------------------------
# Scoring - composite weighted score normalized to [0, 100].
# ---------------------------------------------------------------------------
def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _minmax(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0
    return _clip01((x - lo) / (hi - lo))


def scoreStock(
    stock: dict,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> float:
    """Score only observations present in a current research record."""
    snapshot = research_data or {}
    ticker = str(stock.get("ticker", "")).upper()
    live = stock.get("_live_research") or _research_for(snapshot, ticker)
    if not live:
        raise ValueError(f"No live research record is available for {ticker}.")
    return _score_live_stock(stock, live, str(stock.get("_risk_category", "Moderate")), user_profile)[0]


def scoreInstrument(
    instrument: dict,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> float:
    """Score a researched stock; free fund and bond data is not yet comparable."""
    if instrument.get("kind") == "stock":
        return scoreStock(instrument, user_profile=user_profile, research_data=research_data)
    raise ValueError(
        "No verified free, comparable performance and risk data is available "
        f"to rank {instrument.get('kind', 'this asset')} instruments."
    )


def _research_for(snapshot: Dict[str, Any], ticker: str) -> Optional[Dict[str, Any]]:
    price = snapshot.get("prices", {}).get(ticker, {})
    fundamentals = snapshot.get("fundamentals", {}).get(ticker, {})
    news = snapshot.get("news", {}).get(ticker, [])
    ai = snapshot.get("local_ai_analysis", {}).get(ticker)
    if price.get("status") != "ok" or fundamentals.get("status") != "ok":
        return None
    return {
        "price": price,
        "fundamentals": fundamentals,
        "news": news,
        "macro_news": snapshot.get("macro_news", []),
        "ai": ai,
    }


def _score_live_stock(
    instrument: Dict[str, Any],
    live: Dict[str, Any],
    risk_category: str,
    user_profile: Optional[Dict[str, Any]],
) -> tuple[float, Dict[str, float], List[str], List[str]]:
    metrics = live["fundamentals"].get("metrics", {})
    history = live["price"].get("history", [])
    if len(history) < 60:
        raise ValueError(f"Not enough historical prices for {instrument.get('ticker')}.")

    financial_keys = (
        "revenueGrowth", "earningsGrowth", "profitMargins", "returnOnEquity",
        "trailingPE", "priceToBook", "totalDebt", "totalCash", "marketCap",
    )
    available = [metrics[key] for key in financial_keys if key in metrics]
    if len(available) < 2:
        raise ValueError(f"Insufficient company fundamentals for {instrument.get('ticker')}.")

    closes = [float(row["close"]) for row in history if row.get("close")]
    returns = [
        closes[index] / closes[index - 1] - 1.0
        for index in range(1, len(closes))
        if closes[index - 1] > 0
    ]
    if not returns:
        raise ValueError(f"Invalid price history for {instrument.get('ticker')}.")
    recent_count = min(63, len(closes) - 1)
    momentum = closes[-1] / closes[-1 - recent_count] - 1.0
    volatility = (
        math.sqrt(sum(value * value for value in returns) / len(returns))
        * math.sqrt(252)
    )
    peak = max(closes)
    drawdown = closes[-1] / peak - 1.0 if peak > 0 else 0.0

    fundamental_subscores = []
    for key in ("revenueGrowth", "earningsGrowth"):
        if key in metrics:
            fundamental_subscores.append(_minmax(metrics[key], -0.25, 0.35))
    for key in ("profitMargins", "returnOnEquity"):
        if key in metrics:
            fundamental_subscores.append(_minmax(metrics[key], -0.10, 0.35))
    if "totalDebt" in metrics and "totalCash" in metrics:
        debt = max(0.0, metrics["totalDebt"] - metrics["totalCash"])
        market_cap = metrics.get("marketCap", 0.0)
        if market_cap > 0:
            fundamental_subscores.append(1.0 - _minmax(debt / market_cap, 0.0, 0.8))
    if not fundamental_subscores:
        raise ValueError(f"No usable growth, profitability, or leverage data for {instrument.get('ticker')}.")
    fundamental_score = 100.0 * sum(fundamental_subscores) / len(fundamental_subscores)

    valuation_scores = []
    trailing_pe = metrics.get("trailingPE")
    if trailing_pe is not None:
        valuation_scores.append(1.0 - _minmax(trailing_pe, 8.0, 65.0) if trailing_pe > 0 else 0.0)
    price_to_book = metrics.get("priceToBook")
    if price_to_book is not None:
        valuation_scores.append(1.0 - _minmax(price_to_book, 0.5, 12.0) if price_to_book > 0 else 0.0)
    news = live.get("news", [])
    ai = live.get("ai")
    company_sentiment = (
        float(ai["sentiment"])
        if ai and isinstance(ai.get("sentiment"), (int, float))
        else (
            sum(float(item.get("sentiment", 0.0)) for item in news) / len(news)
            if news else None
        )
    )
    macro_news = live.get("macro_news", [])
    macro_sentiment = (
        sum(float(item.get("sentiment", 0.0)) for item in macro_news) / len(macro_news)
        if macro_news else None
    )
    if company_sentiment is not None and macro_sentiment is not None:
        sentiment = 0.7 * company_sentiment + 0.3 * macro_sentiment
    else:
        sentiment = company_sentiment if company_sentiment is not None else macro_sentiment

    max_volatility = {"Conservative": 0.32, "Moderate": 0.48, "Aggressive": 0.70}.get(
        risk_category, 0.48
    )
    suitability_score = 100.0 * (
        1.0 - _minmax(volatility, 0.12, max_volatility)
    )
    if user_profile:
        horizon = float(user_profile.get("investment_horizon_years", 10))
        if horizon <= 3:
            suitability_score = min(suitability_score, 45.0)
        elif horizon >= 10:
            suitability_score = min(100.0, suitability_score + 8.0)
        goals = user_profile.get("goals", [])
        if "retirement" in goals and metrics.get("dividendYield", 0.0) > 0:
            suitability_score = min(100.0, suitability_score + 5.0)

    subscores: Dict[str, Optional[float]] = {
        "fundamentals": fundamental_score,
        "valuation": (
            100.0 * sum(valuation_scores) / len(valuation_scores)
            if valuation_scores else None
        ),
        "momentum": 100.0 * _minmax(momentum, -0.30, 0.30),
        "news": 50.0 * (sentiment + 1.0) if sentiment is not None else None,
        "stability": 100.0 * (1.0 - _minmax(volatility, 0.10, max_volatility)),
        "suitability": suitability_score,
    }
    configured_weights = SCORE_WEIGHTS
    active_weight = sum(configured_weights[key] for key, value in subscores.items() if value is not None)
    if active_weight == 0:
        raise ValueError(f"No usable scoring data for {instrument.get('ticker')}.")
    breakdown = {
        key: round(float(value), 2)
        for key, value in subscores.items() if value is not None
    }
    total = sum(
        configured_weights[key] * float(value)
        for key, value in subscores.items() if value is not None
    ) / active_weight

    strengths = []
    risks = []
    if metrics.get("revenueGrowth", 0.0) > 0:
        strengths.append(f"Provider-reported revenue growth: {metrics['revenueGrowth']:.1%}")
    if metrics.get("profitMargins", 0.0) > 0:
        strengths.append(f"Provider-reported profit margin: {metrics['profitMargins']:.1%}")
    if metrics.get("earningsGrowth", 0.0) < 0:
        risks.append(f"Provider-reported earnings growth is negative ({metrics['earningsGrowth']:.1%})")
    if "totalDebt" in metrics and "totalCash" in metrics:
        net_debt = metrics["totalDebt"] - metrics["totalCash"]
        if net_debt > 0:
            risks.append("Provider reports net debt on the balance sheet")
        else:
            strengths.append("Provider reports cash at least equal to total debt")
    if volatility > max_volatility * 0.75:
        risks.append(f"Elevated annualized historical volatility ({volatility:.1%})")
    if drawdown < -0.25:
        risks.append(f"Price is {abs(drawdown):.1%} below its 1-year observed high")
    if not news:
        risks.append("No matching recent news headlines were found; this is not a neutral signal")
    return round(max(0.0, min(100.0, total)), 2), breakdown, strengths, risks


# ---------------------------------------------------------------------------
# Recommendation dataclass
# ---------------------------------------------------------------------------
@dataclass
class Recommendation:
    ticker: str
    name: str
    kind: str                      # "stock" | "fund" | "bond"
    bucket: str                    # "equity" | "debt"
    sector_or_category: str = ""   # sector or fund/bond category
    score: float = 0.0
    target_weight_pct: float = 0.0 # share of total portfolio
    explanation: str = ""          # human-readable pick justification
    attributes: Dict[str, Any] = field(default_factory=dict)
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    strengths: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    latest_news: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    data_freshness: str = ""


# ---------------------------------------------------------------------------
# Ranking & Selection
# ---------------------------------------------------------------------------
def rankAndSelect(scoredList: list, topN: int) -> list:
    """Sort scored candidates by score (desc) and return the top N entries."""
    scored = []
    for item in scoredList:
        if isinstance(item, dict) and "score" in item:
            scored.append(item)
        else:
            score, inst = item
            inst = dict(inst)
            inst["score"] = score
            scored.append(inst)
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:topN]


def selectTopStocks(
    scoredList: list,
    N: int,
    user_profile: Optional[Dict[str, Any]] = None,
) -> list:
    """Select top N stocks while balancing sector diversification and user goal fit."""
    scored = sorted(scoredList, key=lambda d: d["score"], reverse=True)
    by_sector: Dict[str, List[Dict[str, Any]]] = {}
    for item in scored:
        inst = item if isinstance(item, dict) and "bucket" in item else dict(item[-1])
        sec = inst.get("sector", "Other")
        by_sector.setdefault(sec, []).append(inst)

    # Sector priority based on user profile goals:
    # Retirement prioritizes steady dividend generators (FMCG, BFSI, IT)
    # Wealth Growth prioritizes capex & high-growth (Electronics, Infra, Energy, BFSI)
    goals = user_profile.get("goals", []) if user_profile else []
    priority_order = []
    if "wealth_growth" in goals:
        priority_order = ["Electronics", "Infra", "Energy", "BFSI", "Realty", "Telecom", "IT", "Consumer", "FMCG"]
    elif "retirement" in goals:
        priority_order = ["FMCG", "BFSI", "IT", "Energy", "Consumer", "Infra", "Telecom"]
    else:
        priority_order = ["BFSI", "IT", "Energy", "Infra", "FMCG", "Electronics", "Telecom", "Consumer", "Realty"]

    all_keys = [s for s in priority_order if s in by_sector] + [s for s in by_sector if s not in priority_order]

    result: List[Dict[str, Any]] = []
    round_i = 0
    while len(result) < N and any(by_sector.values()):
        sec = all_keys[round_i % len(all_keys)]
        if by_sector.get(sec):
            result.append(by_sector[sec].pop(0))
        round_i += 1

    return result


# ---------------------------------------------------------------------------
# Explanation generation - plain-language, traceable to inputs & research.
# ---------------------------------------------------------------------------
def explainStockPick(
    stock: dict,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a summary only from a live research record."""
    ticker = str(stock.get("ticker", "")).upper()
    live = stock.get("_live_research") or _research_for(research_data or {}, ticker)
    if not live:
        raise ValueError(f"No current, verifiable research is available for {ticker}.")
    metrics = live["fundamentals"].get("metrics", {})
    return (
        f"{stock.get('name', ticker)} ({ticker}): daily price history through "
        f"{live['price'].get('last_price_date', 'an unknown date')}; provider-reported "
        f"revenue growth {metrics.get('revenueGrowth', 'unavailable')}; provider-reported "
        f"earnings growth {metrics.get('earningsGrowth', 'unavailable')}."
    )


def explainRecommendation(
    instrument: dict,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Decline to explain a mock fund/bond metric as a researched recommendation."""
    raise ValueError(
        "Current free public data is insufficient to provide comparable fund or "
        f"bond analysis for {instrument.get('ticker', 'this instrument')}."
    )


def _explain(
    inst: Dict[str, Any],
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> str:
    if inst.get("kind") == "stock":
        return explainStockPick(inst, user_profile=user_profile, research_data=research_data)
    return explainRecommendation(inst, user_profile=user_profile, research_data=research_data)


def buildRecommendations(
    riskCategory: str,
    allocation: Dict[str, float],
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
    equity_top: int = 3,
    debt_top: int = 2,
) -> List[Recommendation]:
    """Rank current, evidence-backed listed stocks; do not score mock prices.

    Research failures are recorded in the supplied snapshot. Instruments with
    unavailable, stale, or insufficient required data are omitted.
    """
    if riskCategory not in RISK_LABELS:
        raise ValueError(f"Unknown risk category: {riskCategory}")
    universe = load_instruments()
    snapshot = research_data or research_provider.build_research_snapshot(universe)
    if not isinstance(snapshot, dict):
        raise ValueError("Research provider returned an invalid snapshot.")

    rules = FILTER_RULES[riskCategory]
    candidates: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for row in universe:
        if row.get("kind") != "stock":
            continue
        ticker = str(row.get("ticker", "")).upper()
        live = _research_for(snapshot, ticker)
        if not live:
            rejected.append(f"{ticker}: current price history or fundamentals unavailable")
            continue
        price_data = live["price"]
        if price_data.get("freshness") != "latest available" or price_data.get("age_days", 99) > 4:
            rejected.append(f"{ticker}: price history is stale")
            continue
        try:
            metrics = live["fundamentals"].get("metrics", {})
            history = price_data.get("history", [])
            if len(history) < 60:
                raise ValueError("insufficient price history")
            stock = {
                "ticker": ticker,
                "name": row.get("name", ticker),
                "sector": row.get("sector", "Unknown"),
                "kind": "stock",
                "bucket": EQUITY_BUCKET,
                "_risk_category": riskCategory,
                "_live_research": live,
            }
            if metrics.get("beta") is not None and metrics["beta"] > rules["max_beta_stock"]:
                rejected.append(f"{ticker}: provider-reported beta exceeds this profile's limit")
                continue
            closes = [float(item["close"]) for item in history if item.get("close")]
            if len(closes) < 60:
                raise ValueError("insufficient valid closing prices")
            daily_returns = [
                closes[index] / closes[index - 1] - 1
                for index in range(1, len(closes)) if closes[index - 1] > 0
            ]
            annualized_volatility = (
                math.sqrt(sum(value * value for value in daily_returns) / len(daily_returns))
                * math.sqrt(252)
            )
            if annualized_volatility * 100 > rules["max_vol_stock"]:
                rejected.append(f"{ticker}: observed historical volatility exceeds this profile's limit")
                continue

            score, breakdown, strengths, risks = _score_live_stock(
                stock, live, riskCategory, user_profile
            )
            momentum_days = min(63, len(closes) - 1)
            momentum = closes[-1] / closes[-1 - momentum_days] - 1
            high = max(closes)
            current_drawdown = closes[-1] / high - 1 if high > 0 else 0.0
            news = [
                {
                    "title": item["title"],
                    "url": item["url"],
                    "indexed_at": item.get("indexed_at"),
                    "source_name": item.get("source_name", ""),
                    "sentiment": item.get("sentiment"),
                }
                for item in live.get("news", [])
            ]
            market_news = [
                {
                    "title": item["title"],
                    "url": item["url"],
                    "indexed_at": item.get("indexed_at"),
                    "source_name": item.get("source_name", ""),
                    "sentiment": item.get("sentiment"),
                    "scope": "market-wide",
                }
                for item in live.get("macro_news", [])[:3]
            ]
            sentiment_method = (
                live["ai"].get("provider")
                if live.get("ai")
                else (
                    "company and market headline lexicon"
                    if news and market_news
                    else ("headline lexicon" if news or market_news else "no matching news")
                )
            )
            ai = live.get("ai") or {}
            for item in ai.get("strengths", []):
                if item not in strengths:
                    strengths.append(item)
            for item in ai.get("risks", []):
                if item not in risks:
                    risks.append(item)
            research_sources = [
                live["price"].get("source", {}),
                live["fundamentals"].get("source", {}),
            ]
            research_sources.extend(
                {
                    "name": article.get("source_name") or "GDELT-indexed news",
                    "url": article["url"],
                    "indexed_at": article.get("indexed_at"),
                }
                for article in news
            )
            research_sources.extend(
                {
                    "name": article.get("source_name") or "GDELT-indexed market news",
                    "url": article["url"],
                    "indexed_at": article.get("indexed_at"),
                }
                for article in market_news
            )
            # Keep source references valid and remove duplicates.
            source_keys = set()
            sources = []
            for source in research_sources:
                url = source.get("url")
                if url and url not in source_keys:
                    source_keys.add(url)
                    sources.append(source)

            attrs = {
                "ticker": ticker,
                "name": stock["name"],
                "sector": stock["sector"],
                "kind": "stock",
                "bucket": EQUITY_BUCKET,
                "price_inr": price_data["price"],
                "price_date": price_data["last_price_date"],
                "market_state": price_data.get("market_state"),
                "market_timestamp": price_data.get("market_timestamp"),
                "momentum_3m_pct": round(momentum * 100, 2),
                "volatility_annualized_pct": round(annualized_volatility * 100, 2),
                "drawdown_from_1y_high_pct": round(current_drawdown * 100, 2),
                "fundamental_metrics": metrics,
                "beta": metrics.get("beta"),
                "latest_financial_statement": live["fundamentals"].get("statements", {}),
                "sentiment_method": sentiment_method,
                "sentiment": (
                    ai.get("sentiment")
                    if ai else (
                        (
                            0.7 * sum(item.get("sentiment", 0.0) for item in live["news"]) / len(live["news"])
                            + 0.3 * sum(item.get("sentiment", 0.0) for item in live["macro_news"]) / len(live["macro_news"])
                        ) if live.get("news") and live.get("macro_news") else (
                            sum(item.get("sentiment", 0.0) for item in live.get("news", []))
                            / len(live["news"]) if live.get("news") else (
                                sum(item.get("sentiment", 0.0) for item in live.get("macro_news", []))
                                / len(live["macro_news"]) if live.get("macro_news") else None
                            )
                        )
                    )
                ),
                "price_history": history[-252:],
                "research_source": live["price"].get("source", {}),
            }
            candidates.append({
                "instrument": stock,
                "score": score,
                "breakdown": breakdown,
                "strengths": strengths,
                "risks": risks,
                "news": news,
                "market_news": market_news,
                "sources": sources,
                "attributes": attrs,
            })
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            rejected.append(f"{ticker}: research could not be scored ({exc})")

    snapshot["recommendation_coverage"] = {
        "eligible_stocks": len(candidates),
        "rejected_stocks": rejected,
        "ranked_asset_types": ["NSE-listed stocks"],
        "not_ranked_asset_types": [
            "Mutual funds/ETFs: free AMFI snapshot lacks comparable expense, risk, and return history.",
            "Bonds/T-Bills: no verified free structured yield, maturity, and rating feed is available.",
            "Gold/REITs: not in the researched universe for this release.",
        ],
    }
    picked = sorted(candidates, key=lambda item: item["score"], reverse=True)[:max(0, equity_top)]
    if not picked:
        return []

    equity_weight = float(allocation.get("equity", 0.0))
    per_pick = equity_weight / len(picked)
    recommendations: List[Recommendation] = []
    for candidate in picked:
        attrs = candidate["attributes"]
        ticker = attrs["ticker"]
        metrics = attrs["fundamental_metrics"]
        rationale = (
            f"Ranked from current available research (score {candidate['score']:.1f}/100): "
            f"observed 3-month price change {attrs['momentum_3m_pct']:.1f}%, "
            f"annualized daily-price volatility {attrs['volatility_annualized_pct']:.1f}%, "
            f"and provider-reported fundamentals. News signal: {attrs['sentiment_method']}."
        )
        if candidate["strengths"]:
            rationale += " Strengths: " + "; ".join(candidate["strengths"][:2]) + "."
        if candidate["risks"]:
            rationale += " Risks: " + "; ".join(candidate["risks"][:2]) + "."
        recommendations.append(Recommendation(
            ticker=ticker,
            name=attrs["name"],
            kind="stock",
            bucket=EQUITY_BUCKET,
            sector_or_category=attrs["sector"],
            score=candidate["score"],
            target_weight_pct=round(per_pick, 2),
            explanation=rationale,
            attributes=attrs,
            score_breakdown=candidate["breakdown"],
            strengths=candidate["strengths"],
            risks=candidate["risks"],
            latest_news=candidate["news"],
            sources=candidate["sources"],
            data_freshness=f"Daily history through {attrs['price_date']} (Yahoo source; delay not guaranteed)",
        ))
    return recommendations
