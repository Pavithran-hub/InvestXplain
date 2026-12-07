"""Unit tests verifying full Buy, Sell, View, and Discussion functionality (including Add/Remove stock in discussion)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import stage3_allocation
import stage4_recommendation
import stage5_discussion
import stage6_execution
from research_fixtures import sample_research_snapshot


def test_discussion_prefers_local_ollama_and_includes_recent_history(monkeypatch):
    class FakeChain:
        def invoke(self, values):
            self.values = values
            return "Research-grounded answer."

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "llama3.2:3b"}]}

    chain = FakeChain()
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setattr(stage5_discussion, "_llm_chain", lambda: chain)
    monkeypatch.setattr(stage5_discussion.requests, "get", lambda *args, **kwargs: FakeResponse())

    response = stage5_discussion.discussRecommendation(
        "Explain the score",
        {
            "recommendations": [],
            "conversation_history": [
                {"role": "user", "content": "What does volatility mean?"},
                {"role": "assistant", "content": "It measures historical price variation."},
            ],
        },
    )

    assert response == "Research-grounded answer."
    assert "Local Ollama ready" in stage5_discussion.chat_provider_label()
    assert "What does volatility mean?" in chain.values["question"]
    assert chain.values["question"].endswith("Current question: Explain the score")


def test_nonlocal_ollama_is_ignored_and_chat_falls_back(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.com")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert "Rule-based chat" in stage5_discussion.chat_provider_label()
    answer = stage5_discussion.discussRecommendation(
        "Explain my risk profile",
        {"risk_category": "Moderate", "allocation": {}, "recommendations": []},
    )
    assert "Moderate" in answer


def test_chat_provider_status_reports_missing_local_model(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "another-model:latest"}]}

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(stage5_discussion.requests, "get", lambda *args, **kwargs: FakeResponse())

    status = stage5_discussion.chat_provider_label()
    assert "not installed" in status
    assert "ollama pull llama3.2:3b" in status


def test_chat_provider_status_reports_ready_local_model(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "llama3.2:3b"}]}

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(stage5_discussion.requests, "get", lambda *args, **kwargs: FakeResponse())

    assert stage5_discussion.chat_provider_label() == "Local Ollama ready (llama3.2:3b)"


def test_chat_provider_status_reports_local_server_unavailable(monkeypatch):
    def fail_request(*args, **kwargs):
        raise stage5_discussion.requests.ConnectionError("not running")

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(stage5_discussion.requests, "get", fail_request)

    assert "Ollama is configured but unavailable" in stage5_discussion.chat_provider_label()


def test_discussion_answers_all_functions(monkeypatch):
    monkeypatch.setattr(stage5_discussion, "_configured_llm", lambda: None)
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {
        "risk_category": "Moderate",
        "allocation": alloc,
        "recommendations": recs,
        "risk_explanation": "Moderate risk classification",
    }

    # 1. Discuss BUY
    buy_ans = stage5_discussion.discussRecommendation("How does buy execution work?", context)
    assert "BUY" in buy_ans or "buy" in buy_ans
    assert "MegaBull" in buy_ans

    # 2. Discuss SELL
    sell_ans = stage5_discussion.discussRecommendation("How to sell stocks?", context)
    assert "SELL" in sell_ans or "sell" in sell_ans

    # 3. Discuss VIEW
    view_ans = stage5_discussion.discussRecommendation("How can I view my orders and portfolio?", context)
    assert "View Orders" in view_ans or "VIEW" in view_ans or "orders" in view_ans

    # 4. Discuss Risk
    risk_ans = stage5_discussion.discussRecommendation("Explain my risk profile and SHAP score", context)
    assert "Moderate" in risk_ans


def test_discussion_add_stock_to_portfolio():
    alloc = stage3_allocation.allocateAssets("Moderate")
    snapshot = sample_research_snapshot()
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=snapshot
    )
    initial_count = len(recs)
    initial_tickers = {r.ticker for r in recs}

    context = {
        "risk_category": "Moderate",
        "allocation": alloc,
        "recommendations": recs,
        "research_snapshot": snapshot,
    }

    # Pick a stock not currently in Moderate recommendations
    candidate = "TCS" if "TCS" not in initial_tickers else "RELIANCE"
    if candidate in initial_tickers:
        candidate = "INFY"

    # User asks to add the stock via chat
    reply = stage5_discussion.discussRecommendation(f"Add stock {candidate} to my portfolio", context)

    assert "Added" in reply or "portfolio" in reply
    assert candidate in reply
    assert len(recs) == initial_count + 1
    assert any(r.ticker == candidate for r in recs)

    # Weights must be rebalanced properly across equity
    equity_recs = [r for r in recs if r.bucket == "equity"]
    total_eq_wt = sum(r.target_weight_pct for r in equity_recs)
    assert abs(total_eq_wt - alloc["equity"]) < 1.0


def test_discussion_remove_stock_from_portfolio():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    assert len(recs) > 0
    to_remove = recs[0].ticker
    initial_len = len(recs)

    context = {
        "risk_category": "Moderate",
        "allocation": alloc,
        "recommendations": recs,
    }

    reply = stage5_discussion.discussRecommendation(f"Remove {to_remove}", context)
    assert "Removed" in reply
    assert to_remove in reply
    assert len(recs) == initial_len - 1
    assert not any(r.ticker == to_remove for r in recs)


def test_discussion_sector_breakdown():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {"recommendations": recs, "allocation": alloc, "risk_category": "Moderate"}
    reply = stage5_discussion.discussRecommendation("Show my sector breakdown and diversification", context)
    assert "Sector Breakdown" in reply or "Diversification" in reply
    assert "|" in reply  # Markdown table


def test_discussion_stress_test_market_crash():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {"recommendations": recs, "allocation": alloc, "risk_category": "Moderate"}
    reply = stage5_discussion.discussRecommendation("What if the market crashes by 20%?", context)
    assert "Stress Test" in reply or "Correction" in reply
    assert "Equities" in reply
    assert "Cash Buffer" in reply


def test_discussion_compare_instruments():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {"recommendations": recs, "allocation": alloc, "risk_category": "Moderate"}
    reply = stage5_discussion.discussRecommendation("Compare TCS and INFY", context)
    assert "Comparison" in reply
    assert "TCS" in reply or "Tata Consultancy" in reply
    assert "INFY" in reply or "Infosys" in reply


def test_discussion_set_stock_weight():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {"recommendations": recs, "allocation": alloc, "risk_category": "Moderate"}
    target_ticker = recs[0].ticker
    reply = stage5_discussion.discussRecommendation(f"Set {target_ticker} weight to 20%", context)
    assert "Updated" in reply or "weight" in reply
    assert recs[0].target_weight_pct == 20.0


def test_discussion_live_holdings_and_orders_queries():
    alloc = stage3_allocation.allocateAssets("Moderate")
    recs = stage4_recommendation.buildRecommendations(
        "Moderate", alloc, research_data=sample_research_snapshot()
    )
    context = {"recommendations": recs, "allocation": alloc, "risk_category": "Moderate"}
    reply_h = stage5_discussion.discussRecommendation("Show my holdings", context)
    assert "Holdings" in reply_h or "holdings" in reply_h or "MegaBull" in reply_h

    reply_o = stage5_discussion.discussRecommendation("Show my orders", context)
    assert "Order" in reply_o or "orders" in reply_o or "MegaBull" in reply_o


def test_stage6_execution_buy_sell_view_dryrun():
    # 1. Custom BUY order (dry run)
    buy_res = stage6_execution.executeCustomOrder(
        ticker="RELIANCE",
        qty=5,
        side="BUY",
        dry_run=True,
    )
    assert buy_res["status"] == "dry_run"
    assert len(buy_res["orders"]) == 1
    assert buy_res["orders"][0]["ticker"] == "RELIANCE"

    # 2. Custom SELL order (dry run)
    sell_res = stage6_execution.executeSellOrders(
        [{"ticker": "RELIANCE", "quantity": 5}],
        dry_run=True,
    )
    assert sell_res["status"] == "dry_run"
    assert len(sell_res["orders"]) == 1
    assert sell_res["orders"][0]["side"] == "SELL"

    # 3. View functions return structured dicts/lists safely even without live connection
    orders = stage6_execution.viewOrders()
    assert isinstance(orders, dict)
    assert "status" in orders

    positions = stage6_execution.viewPositions()
    assert isinstance(positions, (dict, list))

    holdings = stage6_execution.viewHoldings()
    assert isinstance(holdings, (dict, list))


if __name__ == "__main__":
    test_discussion_answers_all_functions()
    print("PASS test_discussion_answers_all_functions")
    test_discussion_add_stock_to_portfolio()
    print("PASS test_discussion_add_stock_to_portfolio")
    test_discussion_remove_stock_from_portfolio()
    print("PASS test_discussion_remove_stock_from_portfolio")
    test_stage6_execution_buy_sell_view_dryrun()
    print("PASS test_stage6_execution_buy_sell_view_dryrun")
    print("ALL TESTS PASSED!")
