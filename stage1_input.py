"""
stage1_input.py - InvestXplain Stage 1: guided user input.

Collects the user's financial profile via a guided Streamlit form and structures the
raw responses into a feature vector for the Stage 2 XGBoost risk classifier.


Encoding scheme (documented here and implemented in encode_profile_features):

  Numeric fields(passed through as-is, natural units):
    age (years); income (annual INR); savings (total investable INR;
    investment_horizon_years (whole years)


  Categorical fields(explicitly encoded, never ordinal ints:
    risk_appetite -> three one-hot columns:
        risk_appetite_Conservative / _Moderate / _Aggressive
    goals -> multi-hot flags(one column per goal; NOT mutually exclusive):
        goal_retirement / goal_wealth_growth / goal_short_term_gains

  Derived numeric field(added by buildUserProfile:
    age_invest_horizon_ratio = age / max(horizon, 1) - encodes the
      "how long do I have to recover from a drawdown" intuition directly,
      so the model need not re-learn division.



Why this encoding? XGBoost treats each column as an independent numeric split
candidate. One-hot/multi-hot flags let the model learn sharp conditional rules
("only Aggressive if risk_appetite_Aggressive == 1") that plain integer codes
cannot express as cleanly,and they make SHAP attributions human-readable
("goal_short_term_gains pushed risk up by +0.21"..
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

# Encoding contract(shared with Stage 2 via import; Stage 1 owns it)
RISK_APPETITE_VALUES: List[str] = ["Conservative", "Moderate", "Aggressive"]
GOAL_VALUES: List[str] = ["retirement", "wealth_growth", "short_term_gains"]

# Canonical feature order. DO NOT reorder without re-training the cached model
FEATURE_COLUMNS: List[str] = [
    "age",
    "income",
    "savings",
    "investment_horizon_years",
    "age_invest_horizon_ratio",
    "risk_appetite_Conservative",
    "risk_appetite_Moderate",
    "risk_appetite_Aggressive",
    "goal_retirement",
    "goal_wealth_growth",
    "goal_short_term_gains",
]

N_FEATURES: int = len(FEATURE_COLUMNS)


def _coerce_float(value: Any) -> float | None:
    """Convert supported numeric inputs to float while tolerating strings."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            return None
    return None


def encode_profile_features(form_data: Dict[str, Any]) -> Dict[str, float]:
    """Validate and encode raw profile values into the canonical feature mapping."""
    errors = _validate_raw_inputs(form_data)
    if errors:
        raise ValueError("; ".join(errors))

    age = _coerce_float(form_data.get("age"))
    income = _coerce_float(form_data.get("income"))
    savings = _coerce_float(form_data.get("savings"))
    horizon = _coerce_float(form_data.get("investment_horizon_years"))
    appetite = str(form_data.get("risk_appetite", "")).strip()
    goals = list(form_data.get("goals", []) or [])

    row: Dict[str, float] = {
        "age": age if age is not None else 0.0,
        "income": income if income is not None else 0.0,
        "savings": savings if savings is not None else 0.0,
        "investment_horizon_years": horizon if horizon is not None else 0.0,
        "age_invest_horizon_ratio": (age or 0.0) / max((horizon or 0.0), 1.0),
    }
    for risk_label in RISK_APPETITE_VALUES:
        row[f"risk_appetite_{risk_label}"] = 1.0 if appetite == risk_label else 0.0
    normalized_goals = set()
    for goal in goals:
        if isinstance(goal, str):
            normalized_goals.add(goal.strip().lower())
    for goal in GOAL_VALUES:
        row[f"goal_{goal}"] = 1.0 if goal in normalized_goals else 0.0

    return {column: row[column] for column in FEATURE_COLUMNS}


def buildUserProfile(form_data: Dict[str, Any]) -> np.ndarray | pd.DataFrame:
    """Structure raw form responses into a feature vector for Stage 2.

    Keys of form_data (Streamlit form values):
        age: int|float; income: int|float (annual INR);
        savings: int|float; investment_horizon_years: int|float;
        risk_appetite: str (one of RISK_APPETITE_VALUES);
        goals: list[str] (subset of GOAL_VALUES



    Returns
    -------
    pd.DataFrame with columns in FEATURE_COLUMNS order(row 0 is the user)
    This shape is what classifyRisk / explainRisk expect and is passed to Stage 2


    Raises
    ------
    ValueError with a single "; "-joined message containing all validation errors,
    for Streamlit to split on "; " and render each as st.error
    """
    row = encode_profile_features(form_data)

    # Reorder to the canonical column order(defensive: dict input may arrive
    # in any order;numpy consumers rely on position)
    df = pd.DataFrame([[row[col] for col in FEATURE_COLUMNS]], index=[0],
                        columns=FEATURE_COLUMNS)
    return df.reindex(columns=FEATURE_COLUMNS)


def _validate_raw_inputs(raw: Dict[str, Any]) -> List[str]:
    """Return a list of human-readable validation errors for the raw form dict.
    Streamlit callers render each via st.error().
    """
    errors: List[str] = []

    age = _coerce_float(raw.get("age"))
    if age is None or age <= 0:
        errors.append("Age must be a number greater than 0.")
    elif age > 120:
        errors.append("Age looks unrealistic - please enter an age between 1 and 120.")

    income = _coerce_float(raw.get("income"))
    if income is None or income < 0:
        errors.append("Annual income must be a non-negative number (INR).")

    savings = _coerce_float(raw.get("savings"))
    if savings is None or savings < 0:
        errors.append("Savings must be a non-negative number (INR).")

    horizon = _coerce_float(raw.get("investment_horizon_years"))
    if horizon is None or horizon <= 0:
        errors.append("Investment horizon must be a number greater than 0 years.")
    elif horizon > 50:
        errors.append("Investment horizon looks unrealistic - please enter 1-50 years.")

    appetite = str(raw.get("risk_appetite", "")).strip()
    if appetite not in RISK_APPETITE_VALUES:
        errors.append("Please select a risk appetite (Conservative, Moderate, or Aggressive).")

    goals = raw.get("goals")
    if not goals or not isinstance(goals, (list, tuple, set)):
        errors.append("Please select at least one financial goal.")
    else:
        for goal in goals:
            if str(goal).strip().lower() not in GOAL_VALUES:
                errors.append(f"Unknown financial goal: '{goal}'.")

    return errors


def render_stage1_form(
    initial_data: Dict[str, Any] | None = None,
    user_id: int | None = None,
) -> Dict[str, Any] | None:
    """Draw the guided Streamlit form.

    Returns the raw form_data dict if the user pressed "Analyse my risk profile";
    None (and renders st.error messages) if validation fails. Callers feed the
    result into buildUserProfile().
    """
    import streamlit as st

    initial_data = initial_data or {}
    widget_scope = str(user_id) if user_id is not None else "anonymous"
    st.subheader("Tell us about yourself - Stage 1: User Input")
    with st.form(f"profile_form_{widget_scope}"):
        c1, c2 = st.columns(2)
        age = c1.number_input(
            "Age (years)", min_value=1, max_value=120,
            value=int(initial_data.get("age", 30)), step=1,
            key=f"profile_age_{widget_scope}",
        )
        income = c2.number_input(
            "Annual income (INR)", min_value=0,
            value=int(initial_data.get("income", 600000)), step=10000, format="%d",
            key=f"profile_income_{widget_scope}",
        )
        c3, c4 = st.columns(2)
        savings = c3.number_input(
            "Total investable savings (INR)", min_value=0,
            value=int(initial_data.get("savings", 250000)), step=10000, format="%d",
            key=f"profile_savings_{widget_scope}",
        )
        horizon = c4.number_input(
            "Investment horizon (years)", min_value=1, max_value=50,
            value=int(initial_data.get("investment_horizon_years", 10)), step=1,
            key=f"profile_horizon_{widget_scope}",
        )
        appetite_value = initial_data.get("risk_appetite", "Moderate")
        appetite_index = (
            RISK_APPETITE_VALUES.index(appetite_value)
            if appetite_value in RISK_APPETITE_VALUES else 1
        )
        appetite = st.radio(
            "Self-reported risk appetite", RISK_APPETITE_VALUES,
            index=appetite_index, horizontal=True,
            key=f"profile_appetite_{widget_scope}",
        )
        initial_goals = initial_data.get("goals", ["retirement"])
        goals = st.multiselect(
            "Financial goals (select all that apply)",
            GOAL_VALUES,
            default=[goal for goal in initial_goals if goal in GOAL_VALUES],
            format_func=lambda g: {"retirement": "Retirement", "wealth_growth": "Wealth growth",
                                  "short_term_gains": "Short-term gains"}.get(g, g),
            key=f"profile_goals_{widget_scope}",
        )
        submitted = st.form_submit_button(
            "Analyse my risk profile", type="primary",
            key=f"profile_submit_{widget_scope}",
        )

    if not submitted:
        return None

    form_data = {
        "age": age,
        "income": income,
        "savings": savings,
        "investment_horizon_years": horizon,
        "risk_appetite": appetite,
        "goals": goals,
    }
    errors = _validate_raw_inputs(form_data)
    if errors:
        for err in errors:
            st.error(err)
        return None
    return form_data
