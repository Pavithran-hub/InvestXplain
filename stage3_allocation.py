"""
stage3_allocation.py - InvestXplain Stage 3: Personalized Asset Allocation.

Maps the Stage 2 risk classification to an equity/debt/cash asset allocation,
dynamically adjusted based on the USER'S PERSONAL INPUTS (investment horizon,
age, goals, savings cushion) and recent macro headline sentiment when available.

Design notes
------------
- Baseline rule table provides institutional baseline reference points.
- Dynamic personalization engine tailors the equity/debt/cash weights to:
    1) Investment Horizon (longer horizons allow higher compounding equity; short horizons need capital protection)
    2) Investor Age & Lifecycle (younger investors have longer runway; near-retirement investors require fixed-income ballast)
    3) Specific Financial Goals (Wealth Growth targets capital appreciation; Retirement emphasizes stability/yield; Short-Term Gains requires liquidity)
    4) Savings Cushion (ratio of investable savings to annual income)
    5) Recent macro headlines can apply a small, bounded sentiment tilt.
- Backward compatible: Calling allocateAssets(riskCategory) without profile falls back cleanly to the baseline table.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

RISK_CATEGORIES: List[str] = ["Conservative", "Moderate", "Aggressive"]

# Baseline benchmark allocation benchmarks
ASSET_ALLOCATION_RULES: Dict[str, Dict[str, float]] = {
    "Conservative": {"equity": 20.0, "debt": 65.0, "cash": 15.0},
    "Moderate": {"equity": 50.0, "debt": 40.0, "cash": 10.0},
    "Aggressive": {"equity": 80.0, "debt": 15.0, "cash": 5.0},
}

CASH_WEIGHTS: Dict[str, float] = {cat: rules["cash"] for cat, rules in ASSET_ALLOCATION_RULES.items()}
DEBT_WEIGHTS: Dict[str, float] = {cat: rules["debt"] for cat, rules in ASSET_ALLOCATION_RULES.items()}
EQUITY_WEIGHTS: Dict[str, float] = {cat: rules["equity"] for cat, rules in ASSET_ALLOCATION_RULES.items()}


def allocateAssets(
    riskCategory: str,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Map a risk category and user inputs to an equity/debt/cash allocation split (in percent).

    Parameters
    ----------
    riskCategory : str
        One of RISK_CATEGORIES (Conservative / Moderate / Aggressive).
    user_profile : dict, optional
        User input responses from Stage 1:
        {"age": int, "income": float, "savings": float, "investment_horizon_years": int,
         "risk_appetite": str, "goals": list[str]}
    research_data : dict, optional
        Research-provider context containing recent macro headline sentiment, if available.

    Returns
    -------
    dict with keys "equity", "debt", "cash" summing to exactly 100.0%.
    """
    if riskCategory not in ASSET_ALLOCATION_RULES:
        raise ValueError(f"Unknown risk category: '{riskCategory}'. Must be one of {RISK_CATEGORIES}.")

    base = dict(ASSET_ALLOCATION_RULES[riskCategory])
    if not user_profile:
        return base

    equity = base["equity"]
    debt = base["debt"]
    cash = base["cash"]

    # 1. INVESTMENT HORIZON ADJUSTMENTS
    # Longer runway compounds through market drawdowns; short runway demands capital preservation.
    horizon = float(user_profile.get("investment_horizon_years", 10))
    if horizon >= 15:
        equity += 7.0
        debt -= 4.0
        cash -= 3.0
    elif horizon >= 10:
        equity += 3.0
        debt -= 2.0
        cash -= 1.0
    elif horizon <= 3:
        equity -= 12.0
        debt += 8.0
        cash += 4.0
    elif horizon < 6:
        equity -= 6.0
        debt += 4.0
        cash += 2.0

    # 2. AGE & LIFECYCLE GLIDEPATH
    # Younger investors have high human capital; older investors near retirement require safety.
    age = float(user_profile.get("age", 35))
    if age < 30:
        equity += 5.0
        debt -= 3.0
        cash -= 2.0
    elif age >= 55:
        equity -= 8.0
        debt += 6.0
        cash += 2.0
    elif age >= 45:
        equity -= 4.0
        debt += 3.0
        cash += 1.0

    # 3. FINANCIAL GOALS ADJUSTMENT
    goals = user_profile.get("goals", [])
    if "wealth_growth" in goals:
        equity += 6.0
        debt -= 4.0
        cash -= 2.0

    if "retirement" in goals:
        if age >= 45 or horizon <= 7:
            # Capital preservation & income priority
            debt += 6.0
            equity -= 4.0
            cash -= 2.0
        else:
            # Long-term retirement accumulation
            equity += 3.0
            debt -= 2.0
            cash -= 1.0

    if "short_term_gains" in goals:
        # Requires dry powder and tactical agility
        cash += 4.0
        debt -= 4.0

    # 4. SAVINGS-TO-INCOME CAPACITY
    income = float(user_profile.get("income", 0))
    savings = float(user_profile.get("savings", 0))
    if income > 0 and savings >= 5.0 * income:
        # Generous safety cushion permits higher strategic equity exposure
        equity += 3.0
        cash -= 3.0
    elif income > 0 and savings < 0.5 * income:
        # Thin liquid cushion requires maintaining liquidity buffer
        cash += 4.0
        equity -= 4.0

    # Headline tone is only a small, bounded tilt; absent data does not imply
    # a neutral market or trigger a fabricated default outlook.
    macro_headlines = (research_data or {}).get("macro_news", [])
    sentiments = [
        float(item["sentiment"])
        for item in macro_headlines
        if isinstance(item, dict) and isinstance(item.get("sentiment"), (int, float))
    ]
    if sentiments:
        macro_sentiment = sum(sentiments) / len(sentiments)
        if macro_sentiment >= 0.2 and riskCategory in ("Moderate", "Aggressive"):
            equity += 2.0
            debt -= 2.0
        elif macro_sentiment <= -0.2:
            equity -= 2.0
            debt += 2.0

    # 6. ENFORCE SAFE CATEGORY BOUNDS & 100% SUM
    if riskCategory == "Conservative":
        equity = max(10.0, min(35.0, equity))
        debt = max(50.0, min(80.0, debt))
        cash = max(8.0, min(25.0, cash))
    elif riskCategory == "Moderate":
        equity = max(35.0, min(65.0, equity))
        debt = max(25.0, min(50.0, debt))
        cash = max(5.0, min(20.0, cash))
    else:  # Aggressive
        equity = max(65.0, min(90.0, equity))
        debt = max(5.0, min(25.0, debt))
        cash = max(3.0, min(15.0, cash))

    total = equity + debt + cash
    eq_final = round((equity / total) * 100.0, 1)
    debt_final = round((debt / total) * 100.0, 1)
    cash_final = round(100.0 - eq_final - debt_final, 1)

    return {
        "equity": eq_final,
        "debt": debt_final,
        "cash": cash_final,
    }


def explain_allocation(
    allocation: Dict[str, float],
    risk_category: str,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a clear, human-readable justification for the customized allocation."""
    if not user_profile:
        return f"Standard rule-based {risk_category} benchmark allocation."

    age = user_profile.get("age", 30)
    horizon = user_profile.get("investment_horizon_years", 10)
    goals = [g.replace("_", " ").title() for g in user_profile.get("goals", [])]
    goals_str = ", ".join(goals) or "Capital Growth"

    points: List[str] = [
        f"**Personalized for your {horizon}-year horizon & Age {age}:** "
        f"Allocation allocates **{allocation['equity']:.1f}% to Equity**, "
        f"**{allocation['debt']:.1f}% to Debt**, and **{allocation['cash']:.1f}% to Cash**.",
        f"**Goals Alignment ({goals_str}):** Tailored to support your specific goals "
        f"while maintaining liquidity buffer.",
    ]
    macro_headlines = (research_data or {}).get("macro_news", [])
    if macro_headlines:
        points.append(
            f"**Market context:** A bounded allocation tilt considered the tone of "
            f"{len(macro_headlines)} recent GDELT-indexed macro headlines. Headlines "
            "are incomplete and are not a forecast."
        )
    else:
        points.append(
            "**Market context:** No current macro headlines were available; no market "
            "tilt was applied."
        )
    return "\n\n".join(points)


def render_allocation(
    risk_category: str,
    user_profile: Optional[Dict[str, Any]] = None,
    research_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Streamlit renderer for Stage 3 (called by app.py on the shared Stage 2+3 screen)."""
    import pandas as pd
    import streamlit as st

    st.subheader("Suggested asset allocation (Stage 3)")
    allocation = allocateAssets(risk_category, user_profile=user_profile, research_data=research_data)

    df = pd.DataFrame({
        "Asset class": [k.capitalize() for k in allocation.keys()],
        "Weight (%)": list(allocation.values()),
        "INR per ₹100": [f"₹{w:.1f}" for w in allocation.values()],
    })
    st.dataframe(df, hide_index=True, width="stretch")

    explanation_text = explain_allocation(
        allocation,
        risk_category,
        user_profile,
        research_data,
    )
    st.caption(explanation_text)

    return allocation
