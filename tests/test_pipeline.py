"""
tests/test_pipeline.py - headless end-to-end validation of InvestXplain
Stages 1-5 (no Streamlit UI, no API key needed).

Run:  python -m pytest tests/ -q
or:   python tests/test_pipeline.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import stage1_input
import stage2_risk
import stage3_allocation
import stage4_recommendation
import stage5_discussion
from research_fixtures import sample_research_snapshot

# Sample profiles covering all three risk categories
SAMPLE_FORMS = [
    {"age": 62, "income": 500000, "savings": 4_000_000, "investment_horizon_years": 4,
     "risk_appetite": "Conservative", "goals": ["retirement"]},
    {"age": 34, "income": 1_200_000, "savings": 300_000, "investment_horizon_years": 12,
     "risk_appetite": "Moderate", "goals": ["wealth_growth"]},
    {"age": 25, "income": 900_000, "savings": 80_000, "investment_horizon_years": 20,
     "risk_appetite": "Aggressive", "goals": ["wealth_growth", "short_term_gains"]},
]


def test_stage1_build_user_profile_shape():
    fv = stage1_input.buildUserProfile(SAMPLE_FORMS[0])
    assert isinstance(fv, pd.DataFrame)
    assert list(fv.columns) == stage1_input.FEATURE_COLUMNS
    assert fv.shape == (1, stage1_input.N_FEATURES)
    assert fv.iloc[0].to_dict() == stage1_input.encode_profile_features(SAMPLE_FORMS[0])
    # one-hot appetite must sum to 1 across the three appetite columns
    app_cols = [c for c in stage1_input.FEATURE_COLUMNS if c.startswith("risk_appetite_")]
    assert abs(float(fv[app_cols].sum(axis=1).iloc[0]) - 1.0) < 1e-9


def test_stage2_classify_and_explain():
    fv = stage1_input.buildUserProfile(SAMPLE_FORMS[1])
    risk = stage2_risk.classifyRisk(fv)
    assert risk in stage2_risk.RISK_LABELS
    expl = stage2_risk.explainRisk(fv)
    assert expl["predicted_category"] == risk
    assert "contributions" in expl and len(expl["contributions"]) == stage1_input.N_FEATURES
    assert "text_summary" in expl and expl["text_summary"]


def test_stage3_allocation():
    for label in stage3_allocation.RISK_CATEGORIES:
        alloc = stage3_allocation.allocateAssets(label)
        assert set(alloc) == {"equity", "debt", "cash"}
        assert abs(sum(alloc.values()) - 100.0) < 1e-6
    try:
        stage3_allocation.allocateAssets("NotARisk")
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_stage4_recommendations():
    alloc = stage3_allocation.allocateAssets("Moderate")
    snapshot = sample_research_snapshot()
    recs = stage4_recommendation.buildRecommendations("Moderate", alloc, research_data=snapshot)
    assert len(recs) >= 1
    for r in recs:
        assert r.ticker and r.name
        assert r.kind in ("stock", "fund", "bond")
        assert r.bucket in ("equity", "debt")
        assert 0.0 < r.score <= 100.0
        assert r.explanation
        assert r.score_breakdown
        assert r.sources
        assert r.latest_news
    # every pick must actually exist in the universe
    universe = stage4_recommendation.load_instruments()
    tickers = {u["ticker"] for u in universe}
    assert all(r.ticker in tickers for r in recs)
    # stock-level picks must be present
    assert any(r.kind == "stock" for r in recs)


def test_stage4_conservative_prefers_low_beta():
    alloc = stage3_allocation.allocateAssets("Conservative")
    recs = stage4_recommendation.buildRecommendations(
        "Conservative", alloc, research_data=sample_research_snapshot()
    )
    stocks = [r for r in recs if r.kind == "stock"]
    for s in stocks:
        assert float(s.attributes.get("beta", 9.9)) <= 0.9  # FILTER_RULES max_beta_stock


def test_stage5_present_and_discuss_offline():
    alloc = stage3_allocation.allocateAssets("Conservative")
    recs = stage4_recommendation.buildRecommendations(
        "Conservative", alloc, research_data=sample_research_snapshot()
    )
    summary = stage5_discussion.presentRecommendation(recs)
    assert "Your recommended portfolio" in summary

    context = {"risk_category": "Conservative", "allocation": alloc, "recommendations": recs}
    ans = stage5_discussion.discussRecommendation("Why did you pick these?", context)
    assert isinstance(ans, str) and ans


def test_full_pipeline_each_profile():
    for fd in SAMPLE_FORMS:
        fv = stage1_input.buildUserProfile(fd)
        risk = stage2_risk.classifyRisk(fv)
        expl = stage2_risk.explainRisk(fv)
        alloc = stage3_allocation.allocateAssets(risk)
        recs = stage4_recommendation.buildRecommendations(
            risk, alloc, research_data=sample_research_snapshot()
        )
        assert risk in stage2_risk.RISK_LABELS
        assert expl["waterfall"]["output_value"] > 0.0
        assert len(recs) >= 1


def test_stage4_unavailable_research_never_falls_back_to_sample_metrics():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data={"prices": {}, "fundamentals": {}}
    )
    assert recs == []


def test_gdelt_seen_timestamp_is_parsed_as_index_time():
    import research_data

    assert research_data._gdelt_indexed_time("20260516T123456Z") == (
        "2026-05-16T12:34:56+00:00"
    )
    assert research_data._gdelt_indexed_time("not-a-date") is None


if __name__ == "__main__":
    import traceback

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{len(fns) - failures}/{len(fns)} passed" + (f", {failures} FAILED" if failures else ""))
    sys.exit(1 if failures else 0)