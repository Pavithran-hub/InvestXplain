"""Offline tests for MegaBull agent sell-all preview and confirmation."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = PROJECT_ROOT / "megabull_agent"
sys.path.insert(0, str(AGENT_DIR))

import agent
import tools
from client import MegaBullAPIError


def test_preview_maps_and_aggregates_holdings_by_symbol(monkeypatch):
    monkeypatch.setattr(
        tools.client,
        "get_holdings",
        lambda: [
            {"instrumentToken": "token-1", "instrumentName": "Tata Motors", "qty": 2},
            {"instrumentToken": "token-1", "instrumentName": "Tata Motors", "qty": 3},
            {"instrumentToken": "token-2", "instrumentName": "Infosys", "qty": 1},
        ],
    )
    monkeypatch.setattr(
        tools,
        "_load_instruments",
        lambda force_refresh=False: [
            {"instrumentToken": "token-1", "tradingSymbol": "TATAMOTORS"},
            {"instrumentToken": "token-2", "tradingSymbol": "INFY"},
        ],
    )

    plan = tools.preview_sell_all_stock_holdings()

    assert [(item["symbol"], item["quantity"]) for item in plan] == [
        ("INFY", 1),
        ("TATAMOTORS", 5),
    ]


def test_preview_refuses_unresolved_holding(monkeypatch):
    monkeypatch.setattr(
        tools.client,
        "get_holdings",
        lambda: [{"instrumentToken": "missing", "qty": 4}],
    )
    monkeypatch.setattr(tools, "_load_instruments", lambda force_refresh=False: [])

    with pytest.raises(MegaBullAPIError, match="Could not resolve every holding"):
        tools.preview_sell_all_stock_holdings()


def test_execution_refuses_changed_holdings(monkeypatch):
    expected = [{"symbol": "TCS", "name": "TCS", "quantity": 3, "instrument_token": "1"}]
    changed = [{"symbol": "TCS", "name": "TCS", "quantity": 4, "instrument_token": "1"}]
    sells = []
    monkeypatch.setattr(tools, "preview_sell_all_stock_holdings", lambda: changed)
    monkeypatch.setattr(tools, "sell_stock", lambda *args, **kwargs: sells.append(args))

    with pytest.raises(MegaBullAPIError, match="holdings changed"):
        tools.execute_sell_all_stock_holdings(expected)
    assert sells == []


def test_sell_all_command_previews_without_selling(monkeypatch):
    plan = [{"symbol": "TCS", "name": "TCS", "quantity": 3, "instrument_token": "1"}]
    sells = []
    monkeypatch.setattr(agent.tools, "preview_sell_all_stock_holdings", lambda: plan)
    monkeypatch.setattr(
        agent.tools,
        "execute_sell_all_stock_holdings",
        lambda holdings: sells.append(holdings),
    )
    agent._pending_sell_all = None

    reply = agent.handle_message("i want to sell all stock", provider="openai")

    assert "TCS" in reply
    assert "CONFIRM SELL ALL" in reply
    assert sells == []
    assert agent._pending_sell_all == plan


def test_sell_all_requires_exact_confirmation(monkeypatch):
    plan = [{"symbol": "TCS", "name": "TCS", "quantity": 3, "instrument_token": "1"}]
    sold = []
    monkeypatch.setattr(agent.tools, "preview_sell_all_stock_holdings", lambda: plan)
    monkeypatch.setattr(
        agent.tools,
        "execute_sell_all_stock_holdings",
        lambda holdings: sold.extend(holdings) or {"status": "submitted"},
    )
    agent._pending_sell_all = None

    agent.handle_message("sell all stocks", provider=None)
    no_order_reply = agent.handle_message("yes", provider=None)

    assert "No orders were placed" in no_order_reply
    assert sold == []
    assert agent._pending_sell_all is None

    agent.handle_message("sell all stocks", provider=None)
    result = agent.handle_message("CONFIRM SELL ALL", provider=None)

    assert "submitted" in result
    assert sold == plan
    assert agent._pending_sell_all is None


def test_cancel_sell_all_discards_preview(monkeypatch):
    plan = [{"symbol": "INFY", "name": "Infosys", "quantity": 2, "instrument_token": "2"}]
    sells = []
    monkeypatch.setattr(agent.tools, "preview_sell_all_stock_holdings", lambda: plan)
    monkeypatch.setattr(
        agent.tools,
        "execute_sell_all_stock_holdings",
        lambda holdings: sells.append(holdings),
    )
    agent._pending_sell_all = None

    agent.handle_message("sell all stocks", provider=None)
    reply = agent.handle_message("CANCEL SELL ALL", provider=None)

    assert "cancelled" in reply
    assert agent._pending_sell_all is None
    assert sells == []
