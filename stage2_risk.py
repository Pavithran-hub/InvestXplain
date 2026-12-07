"""
stage2_risk.py - InvestXplain Stage 2: risk classification (XGBoost + SHAP)

Predicts a risk category (Conservative / Moderate / Aggressive) from the Stage 1
feature vector and explains the prediction feature-by-feature via exact SHAP
TreeExplainer values.

Explainability choice: SHAP over LIME because -
1) SHAP TreeExplainer yields EXACT tree-path attributions (no sampling noise] that
     sum to the model output minus base rate, so waterfall rendering is honest
     and verifiable; LIME fits a linear surrogate with random neighbourhood sampling,
     which variance per-run and can be unfaithful for non-linear models
2) SHAP is additive: sum(contributions) + base value == model output for the
     predicted class, which is exactly what a waterfall plot needs

Synthetic training data((documented assumptions)
------------------------------------
No real labeled data exist yet,so we fabricate a dataset whose LABELS come from
a documented, deterministic rule (_rule_based_label): common-sense finance (
young + long-horizon tolerate more risk; retirement focus prefers stability; etc)
as a stand-in for advisor-provided labels. The rules are used ONLY to generate demo
labels; at inference the model predicts purely from learned XGBoost splits



Swapping in real data later
------------------------------
Replace only load_training_data(): point it at a CSV with the same columns as
FEATURE_COLUMNS plus "risk_category",or swap the body to read your DB.
 No
other code in the pipeline changes
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from stage1_input import (
    FEATURE_COLUMNS,
    N_FEATURES,
    GOAL_VALUES,
    RISK_APPETITE_VALUES,
    encode_profile_features,
)

RISK_LABELS: List[str] = ["Conservative", "Moderate", "Aggressive"]
LABEL_TO_IDX: Dict[str, int] = {label: i for i, label in enumerate(RISK_LABELS)}
IDX_TO_LABEL: Dict[int, str] = {i: label for i, label in enumerate(RISK_LABELS)}

# ---------------------------------------------------------------------------
# Model caching
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "risk_model.joblib")
MODEL_PATH_JSON = os.path.join(MODEL_DIR, "risk_model.json")
META_PATH = os.path.join(MODEL_DIR, "risk_meta.json")
SEED = 42


def _rng() -> random.Random:
    return random.Random(SEED)


def _sample_user(rng: random.Random) -> Dict[str, Any]:
    """Sample one synthetic user raw attributes (plausible Indian retail investor;

    INR units) to feed the demo generator only
    """
    age = rng.randint(22, 70)
    income = int(rng.lognormvariate(13.2, 0.55)) # ~INR 3L - 1.2Cr
    income = max(income, 300_000)
    savings = int(rng.lognormvariate(12.0, 0.9)) # ~INR 60k - 5Cr
    savings = max(savings, 60_000)
    horizon = rng.choice([*range(1, 16)] * 3 + [*range(16, 31)] * 1)
    appetite = rng.choices(RISK_APPETITE_VALUES, weights=[0.34, 0.40, 0.26], k=1)[0]
    n_goals = rng.randint(1, 3)
    goals = rng.sample(GOAL_VALUES, n_goals)
    return {
        "age": age,
        "income": income,
        "savings": savings,
        "investment_horizon_years": horizon,
        "risk_appetite": appetite,
        "goals": goals,
    }


def _rule_based_label(user: Dict[str, Any]) -> str:
    """Deterministic, documented rule assigning a demo risk label to a

    synthetic user(DATA-GENERATION DEVICE ONLY - not the product's inference
    logic; the real inference logic is the trained XGBoost model below))
 Adjustments:
      age <= 35 and horizon >= 10 -> +1 notch (young,long runway
      age >= 55and horizon <= 5 -> -1 notch (near goal
      savings >= 10 * income -> -1 notch (safety cushion
      "short_term_gains" in goals -> +1 notch
      "retirement" in goals and age >= 45 -> -1 notch
      "wealth_growth" in goals -> +1 notch
    Clip to [0,2];final Label = RISK_LABELS[index]"""
    idx = LABEL_TO_IDX[user["risk_appetite"]]
    if user["age"] <= 35 and user["investment_horizon_years"] >= 10:
        idx += 1
    if user["age"] >= float(55) and user["investment_horizon_years"] <= 5:
        idx -= 1
    if user["savings"] >= 10 * user["income"]:
        idx -= 1
    if "short_term_gains" in user["goals"]:
        idx += 1
    if "retirement" in user["goals"] and user["age"] >= 45:
        idx -= 1
    if "wealth_growth" in user["goals"]:
        idx += 1
    idx = max(0, min(2, idx))
    return RISK_LABELS[idx]


def _generate_synthetic_data(n_samples: int = 3000) -> pd.DataFrame:

    """Build the synthetic training DataFrame;see module docstring for the documented
    label rules Returns a DataFrame of FEATURE_COLUMNS plus a label column 
    """
    rng = _rng()
    rows: List[Dict[str, Any]] = []
    while len(rows) < n_samples:
        user = _sample_user(rng)
        label = _rule_based_label(user)
        if rng.random() < 0.07:
            shift = rng.choice([-1, 1])
            idx = max(0, min(2, RISK_LABELS.index(label) + shift))
            label = RISK_LABELS[idx]
        if len(rows) % 3 == 0:
            user["investment_horizon_years"] = min(30, user["investment_horizon_years"] + rng.randint(5, 10))
        feats = encode_profile_features(user)
        feats["risk_category"] = label
        rows.append(feats)
    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["risk_category"])
    return df


def load_training_data(csv_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """THE DATA-SWAP SEAM. Returns (X, y): X has exactly the FEATURE_COLUMNS
    columns, y is the label series (str)

    - If csv_path is given, read it (must contain FEATURE_COLUMNS + "risk_category")
    - Else, generate the documented synthetic dataset (Phase 1 default
    Swapping in real data later requires NO changes beyond this function
    optionally a same-schema CSV

    """
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        missing = [c for c in FEATURE_COLUMNS + ["risk_category"] if c not in df.columns]
        if missing:
            raise ValueError(f"Training CSV missing columns: {missing}")
        X = df[FEATURE_COLUMNS].astype(float)
        y = df["risk_category"].astype(str)
        return X, y
    df = _generate_synthetic_data()
    X = df[FEATURE_COLUMNS].astype(float)
    y = df["risk_category"].astype(str)
    return X,y


def train_risk_model(csv_path: Optional[str] = None) -> xgb.XGBClassifier:
    """Train (and cache) the risk classifier on the synthetic (or CSV-backed) data.
    Returns the trained XGBClassifier;writes models/risk_model.joblib and
    models/risk_meta.json so subsequent runs load instantly.

    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    X, y = load_training_data(csv_path)

    # XGBoost needs integer labels; keep the mapping for decoding later.
    y_enc = y.map(LABEL_TO_IDX)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=SEED, stratify=y_enc
    )
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[stage2] synthetic holdout accuracy: {acc:.3f}")

    model.save_model(MODEL_PATH_JSON)
    try:
        joblib.dump(model, MODEL_PATH)
    except Exception:
        pass
    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "risk_labels": RISK_LABELS,
        "label_to_idx": LABEL_TO_IDX,
        "holdout_accuracy": float(acc),
        "trained_on": "synthetic" if not csv_path else os.path.basename(csv_path)
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta,f, indent=2)
    return model


def ensure_model(csv_path: Optional[str] = None, force_retrain: bool = False) -> xgb.XGBClassifier:
    """Lazy model loader: returns the cached model if present (and the meta
    matches current FEATURE_COLUMNS), otherwise trains it on the fly

    This is what Streamlit calls each rerun, so the UX is instant after the first
    training; headless tests can rely on it too (no pre-training step)
    """
    if (not force_retrain) and os.path.exists(META_PATH):
        try:
            with open(META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("feature_columns") == FEATURE_COLUMNS:
                if os.path.exists(MODEL_PATH_JSON):
                    clf = xgb.XGBClassifier()
                    clf.load_model(MODEL_PATH_JSON)
                    return clf
                if os.path.exists(MODEL_PATH):
                    clf = joblib.load(MODEL_PATH)
                    try:
                        clf.save_model(MODEL_PATH_JSON)
                    except Exception:
                        pass
                    return clf
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Failed to load cached model: {e}")
    return train_risk_model(csv_path=csv_path)


def _as_feature_frame(feature_vector: Any) -> pd.DataFrame:
    """Normalize a Stage 1 output into a one-row DataFrame in FEATURE_COLUMNS order"""
    if isinstance(feature_vector, pd.DataFrame):
        df = feature_vector.reindex(columns=FEATURE_COLUMNS)
        if df.isna().any().any():
            raise ValueError("Feature vector is missing columns required by the model.")
        return df.astype(float)
    arr = np.asarray(feature_vector, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == N_FEATURES:
        return pd.DataFrame(arr, columns=FEATURE_COLUMNS)
    if arr.ndim == 1 and arr.shape[0] == N_FEATURES:
        return pd.DataFrame(arr.reshape(1, -1), columns=FEATURE_COLUMNS)
    raise ValueError(f"Feature vector must have {N_FEATURES} features;got shape{arr.shape}.")


def classifyRisk(feature_vector: Any) -> str:
    """Predict the risk category for a single user feature vector

 Returns the category str(["Conservative"/"Moderate"/"Aggressive" Uses the
    cached/trained model via ensure_model(); fully offline

    """
    model = ensure_model()
    X = _as_feature_frame(feature_vector)
    encoded = int(model.predict(X)[0])
    return IDX_TO_LABEL.get(encoded, str(encoded))


def _build_explanation_text(predicted: str, contribs: List[Dict[str, Any]], probs: Dict[str, float]) -> str:
    """Plain-English gist from the SHAP contributions,pulling out the top push-up
    and push-down factors(used inthe UI and as chat contextin Stage5)
    """
    pushes_up = [c for c in contribs if c["contribution"] > 0][:2]
    pushes_down = [c for c in contribs if c["contribution"] < 0][:2]
    up_text = ", ".join(f.replace("_", " ") for f in [c["feature"] for c in pushes_up]) or "nothing"
    down_text = ", ".join(f.replace("_", " ") for f in [c["feature"] for c in pushes_down]) or "nothing"
    prob = probs.get(predicted, float("nan"))
    return (
        f"The model classifies you as {predicted} (model confidence {prob*100:.0f}%). "
        f"Key factors pushing toward this: {up_text}. "
        f"Factors pulling away: {down_text}."
    )


def explainRisk(feature_vector: Any, model: Optional[xgb.XGBClassifier] = None) -> Dict[str, Any]:
    """Explain a risk classification feature-by-feature via exact SHAP values

 Returns a dict renderable as a bar chart or waterfall plot in Streamlit:
 {
      "predicted_category": str,
      "class_probabilities": {label: float},
      "base_value": float,
      "max_class_idx": int,
      "contributions": [{ "feature": str, "value": float, "contribution": float}],
      "waterfall": { "base_value":..., "expected_value":..., "output_value":...},
      "text_summary": str,
    }
    """
    if model is None:
        model = ensure_model()
    X = _as_feature_frame(feature_vector)
    feats = list(X.columns)
    row = X.iloc[0:1]

    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(row)) # (1, F, C)

    pred_encoded = int(model.predict(row)[0])
    pred_idx = list(model.classes_).index(pred_encoded) if hasattr(model.classes_, "tolist") else pred_encoded
    label_names = [IDX_TO_LABEL.get(int(c), str(c)) for c in model.classes_]
    class_prob = dict(zip(
        label_names,
        [float(p) for p in model.predict_proba(row)[0]],
    ))
    contrib_vector = shap_values[0, :, pred_idx].flatten()

    contributions = [
        {"feature": feats[ifi], "value": float(row[feats[ifi]].iloc[0]), "contribution": float(contrib_vector[ifi])}
        for ifi in range(len(feats))
    ]
    contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)

    expected = explainer.expected_value[pred_idx] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
    base_value = float(expected)
    output_value = base_value + sum(c["contribution"] for c in contributions)
    predicted_label = IDX_TO_LABEL.get(int(model.classes_[pred_idx]), str(model.classes_[pred_idx]))
    text = _build_explanation_text(
        predicted=predicted_label,
        contribs=contributions,
        probs=class_prob,
    )
    return {
        "predicted_category": predicted_label,
        "class_probabilities": class_prob,
        "base_value": base_value,
        "max_class_idx": int(pred_idx),
        "contributions": contributions,
        "waterfall": {
            "base_value": base_value,
            "expected_value": base_value,
            "output_value": output_value,
        },
        "text_summary": text,
    }