"""
tools.py - Agent-facing tool functions.

Each function here is a thin, friendly wrapper around client.py that the
agent (rule-based or LLM) calls directly. Every docstring doubles as the
tool description if wired into an LLM tool-calling framework.

Symbol resolution: MegaBull's order API needs an `instrumentToken`, not
a trading symbol like "TCS". These tools look the symbol up via
client.list_instruments() and cache the result in-process so repeated
calls don't refetch the full instrument list every time.
"""

from typing import Any, Dict, List, Optional

import client
from client import MegaBullAPIError

_instrument_cache: Optional[List[Dict[str, Any]]] = None


def _load_instruments(force_refresh: bool = False) -> List[Dict[str, Any]]:
    global _instrument_cache
    if _instrument_cache is None or force_refresh:
        _instrument_cache = client.list_instruments()
    return _instrument_cache


def resolve_instrument_token(symbol: str) -> Dict[str, Any]:
    """Look up an instrument's token/details by trading symbol or name.

    Matches case-insensitively against tradingSymbol first, falling
    back to instrumentName. Raises MegaBullAPIError if no match or if
    the symbol is ambiguous.
    """
    if not symbol or not symbol.strip():
        raise MegaBullAPIError("Symbol must not be empty.")
    symbol_norm = symbol.strip().upper()

    instruments = _load_instruments()
    exact_symbol_matches = [
        i for i in instruments if str(i.get("tradingSymbol", "")).upper() == symbol_norm
    ]
    if len(exact_symbol_matches) == 1:
        return exact_symbol_matches[0]
    if len(exact_symbol_matches) > 1:
        raise MegaBullAPIError(
            f"Symbol '{symbol}' is ambiguous ({len(exact_symbol_matches)} matches). "
            "Please use a more specific trading symbol."
        )

    name_matches = [
        i for i in instruments if str(i.get("instrumentName", "")).upper() == symbol_norm
    ]
    if len(name_matches) == 1:
        return name_matches[0]
    if len(name_matches) > 1:
        raise MegaBullAPIError(
            f"Symbol '{symbol}' is ambiguous ({len(name_matches)} matches by name). "
            "Please use a more specific trading symbol."
        )

    raise MegaBullAPIError(
        f"Could not find instrument matching '{symbol}'. "
        "Check the spelling or use search_instruments() to browse available symbols."
    )


def _validate_trade_inputs(symbol: str, quantity: int) -> None:
    if not symbol or not symbol.strip():
        raise MegaBullAPIError("Symbol must not be empty.")
    if not isinstance(quantity, int) or quantity <= 0:
        raise MegaBullAPIError(f"Quantity must be a positive integer, got {quantity!r}.")


# ---------------------------------------------------------------------------
# Trading tools
# ---------------------------------------------------------------------------

FALLBACK_PRICES: Dict[str, float] = {
    "RELIANCE": 2900.0, "HDFCBANK": 1650.0, "TCS": 3900.0, "INFY": 1450.0,
    "ITC": 430.0, "ASIANPAINT": 2900.0, "LT": 3800.0, "BHARTIARTL": 1450.0,
    "TITAN": 3800.0, "HINDUNILVR": 2400.0, "BAJFINANCE": 7000.0, "DLF": 1050.0,
    "DIXON": 8500.0, "TATAPOWER": 430.0,
    "SUNPHARMA": 1700.0, "CIPLA": 1550.0, "TATAMOTORS": 950.0, "MARUTI": 12500.0,
    "SBIN": 820.0, "POWERGRID": 330.0,
}


def _resolve_reference_price(instrument: Dict[str, Any], price: Optional[float]) -> Optional[float]:
    """The live MegaBull API rejects MKT orders with a blank price
    (this differs from the published OpenAPI description, which says
    price is only required for LIMIT orders). If the caller didn't
    supply one, try to fill it in from the user's marketwatch using
    the instrument's lastPrice; otherwise fall back to realistic reference
    prices so simulated market orders execute reliably.
    """
    if price is not None:
        return price
    try:
        watch = client.get_marketwatch()
    except MegaBullAPIError:
        watch = []
    token = instrument.get("instrumentToken")
    for row in (watch or []):
        if row.get("instrumentToken") == token and row.get("lastPrice"):
            return row["lastPrice"]
    sym = str(instrument.get("tradingSymbol", "")).strip().upper()
    return FALLBACK_PRICES.get(sym, 1000.0)


def buy_stock(symbol: str, quantity: int, order_type: str = "MKT", duration: str = "CNC",
              price: Optional[float] = None, trigger_price: Optional[float] = None) -> Dict[str, Any]:
    """Place a BUY order for the given symbol and quantity.

    Use for instructions like "buy 10 TCS" or "buy 5 shares of Infosys".
    order_type defaults to MKT (market order). Pass order_type='LIMIT'
    with price, or order_type='SL' with trigger_price, for other order
    types.
    """
    _validate_trade_inputs(symbol, quantity)
    instrument = resolve_instrument_token(symbol)
    resolved_price = _resolve_reference_price(instrument, price)
    if resolved_price is None and order_type.upper() == "MKT":
        raise MegaBullAPIError(
            f"MegaBull requires a reference price for '{symbol}' and none is available "
            "from your marketwatch (add it to your watchlist on trade.megabull.in, or "
            "pass an explicit price=... )."
        )
    return client.place_order(
        instrument_token=instrument["instrumentToken"],
        qty=quantity,
        side="BUY",
        order_type=order_type,
        duration=duration,
        price=resolved_price,
        trigger_price=trigger_price,
    )


def sell_stock(symbol: str, quantity: int, order_type: str = "MKT", duration: str = "CNC",
               price: Optional[float] = None, trigger_price: Optional[float] = None) -> Dict[str, Any]:
    """Place a SELL order for the given symbol and quantity.

    Use for instructions like "sell 10 TCS" or "sell my Infosys holding".
    order_type defaults to MKT (market order).
    """
    _validate_trade_inputs(symbol, quantity)
    instrument = resolve_instrument_token(symbol)
    resolved_price = _resolve_reference_price(instrument, price)
    if resolved_price is None and order_type.upper() == "MKT":
        raise MegaBullAPIError(
            f"MegaBull requires a reference price for '{symbol}' and none is available "
            "from your marketwatch (add it to your watchlist on trade.megabull.in, or "
            "pass an explicit price=... )."
        )
    return client.place_order(
        instrument_token=instrument["instrumentToken"],
        qty=quantity,
        side="SELL",
        order_type=order_type,
        duration=duration,
        price=resolved_price,
        trigger_price=trigger_price,
    )


def preview_sell_all_stock_holdings() -> List[Dict[str, Any]]:
    """Return current delivery holdings as a symbol/quantity liquidation preview."""
    holdings = client.get_holdings()
    if not isinstance(holdings, list):
        raise MegaBullAPIError("MegaBull returned an unexpected holdings response.")

    instruments = _load_instruments(force_refresh=True)
    by_token = {
        str(instrument.get("instrumentToken", "")).strip(): instrument
        for instrument in instruments
        if instrument.get("instrumentToken")
    }
    plan: Dict[str, Dict[str, Any]] = {}
    for holding in holdings:
        if not isinstance(holding, dict):
            raise MegaBullAPIError("MegaBull returned an invalid holding; no preview was created.")
        try:
            quantity = int(holding.get("qty") or 0)
        except (TypeError, ValueError) as exc:
            raise MegaBullAPIError("MegaBull returned a holding with an invalid quantity.") from exc
        if quantity == 0:
            continue
        if quantity < 0:
            raise MegaBullAPIError("MegaBull returned a negative holding quantity; no preview was created.")

        token = str(holding.get("instrumentToken", "")).strip()
        instrument = by_token.get(token)
        if not instrument:
            raise MegaBullAPIError(
                "Could not resolve every holding to a current trading symbol; "
                "no liquidation preview was created."
            )
        symbol = str(instrument.get("tradingSymbol", "")).strip()
        if not symbol:
            raise MegaBullAPIError(
                "A holding has no trading symbol; no liquidation preview was created."
            )

        if token in plan:
            plan[token]["quantity"] += quantity
        else:
            plan[token] = {
                "symbol": symbol,
                "name": str(holding.get("instrumentName") or instrument.get("instrumentName") or symbol),
                "quantity": quantity,
                "instrument_token": token,
            }
    return sorted(plan.values(), key=lambda holding: (holding["symbol"], holding["instrument_token"]))


def execute_sell_all_stock_holdings(
    expected_holdings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Sell a previously previewed delivery portfolio if holdings have not changed."""
    current_holdings = preview_sell_all_stock_holdings()
    if current_holdings != expected_holdings:
        raise MegaBullAPIError(
            "Your holdings changed after the preview. No orders were placed; "
            "request a new preview before confirming."
        )

    orders: List[Dict[str, Any]] = []
    errors: List[str] = []
    for holding in expected_holdings:
        symbol = holding["symbol"]
        quantity = holding["quantity"]
        try:
            result = sell_stock(symbol, quantity)
            orders.append({"symbol": symbol, "quantity": quantity, "result": result})
        except MegaBullAPIError as exc:
            errors.append(f"{symbol}: {exc}")

    if orders and not errors:
        status = "submitted"
    elif orders:
        status = "partial"
    else:
        status = "failed"
    return {"status": status, "orders": orders, "errors": errors}


def modify_pending_order(order_id: int, **fields: Any) -> Dict[str, Any]:
    """Modify a pending order by its order ID (e.g. change qty or price)."""
    return client.modify_order(order_id, **fields)


def cancel_order(order_id: int) -> Dict[str, Any]:
    """Cancel a single pending order by its order ID."""
    results = client.cancel_orders([order_id])
    return results[0] if results else {"id": order_id, "status": "UNKNOWN", "msg": "No response"}


def cancel_multiple_orders(order_ids: List[int]) -> List[Dict[str, Any]]:
    """Cancel multiple pending orders at once, given a list of order IDs."""
    return client.cancel_orders(order_ids)


# ---------------------------------------------------------------------------
# Portfolio / account tools
# ---------------------------------------------------------------------------

def check_portfolio() -> Dict[str, Any]:
    """Return current holdings and open positions - use for "how is my
    portfolio doing?" type questions."""
    return {
        "holdings": client.get_holdings(),
        "positions": client.get_positions(),
    }


def check_orders() -> Dict[str, Any]:
    """Return open and executed orders - use for "show my orders"."""
    return client.list_orders()


def check_balance() -> Dict[str, Any]:
    """Return account profile including virtual money balance - use for
    "what's my balance?" or "check my profile"."""
    return client.get_profile()


def check_marketwatch() -> List[Dict[str, Any]]:
    """Return the user's marketwatch list with live prices."""
    return client.get_marketwatch()


def search_instruments(query: str) -> List[Dict[str, Any]]:
    """Search available tradable instruments by partial symbol or name
    match (case-insensitive). Use to help a user find the right symbol."""
    if not query or not query.strip():
        raise MegaBullAPIError("Search query must not be empty.")
    query_norm = query.strip().upper()
    instruments = _load_instruments()
    return [
        i for i in instruments
        if query_norm in str(i.get("tradingSymbol", "")).upper()
        or query_norm in str(i.get("instrumentName", "")).upper()
    ]


# ---------------------------------------------------------------------------
# Report tools
# ---------------------------------------------------------------------------

def get_virtual_money_report(start_date: str, end_date: str) -> Dict[str, Any]:
    """Get virtual fund report between two dates (yyyy-MM-dd, inclusive)."""
    return client.get_virtual_report(start_date, end_date)


def get_monthly_pl_report(month: int, year: int) -> Dict[str, Any]:
    """Get month-wise P&L report, e.g. get_monthly_pl_report(6, 2026)
    for "show my P&L this month"."""
    return client.get_monthly_report(month, year)


def get_day_pl_report(date: str) -> Dict[str, Any]:
    """Get day-wise position/P&L report for a single date (yyyy-MM-dd)."""
    return client.get_day_report(date)
