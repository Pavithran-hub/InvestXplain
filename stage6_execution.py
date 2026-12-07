"""
stage6_execution.py - InvestXplain Stage 6: wire the approved recommendations
to the MegaBull paper-trading agent (Stage 6 of the capstone, now connected).

The module located in ./megabull_agent provides the client API used for
connectivity checks, market data, and simulated order placement. This module
adds instrument resolution and price fallbacks for symbols outside the
user's marketwatch.

Functions
---------
megabull_connected() -> bool        - live connectivity probe (read-only)
check_connection_status() -> str    - human-readable status for the UI
executeInvestment(approved_recommendations, investable_amount) -> dict
                                    - places BUY orders on MegaBull, returns
                                      {"status", "orders", "message"}
"""
from __future__ import annotations

import csv
import os
import time
from typing import Any, Dict, List, Optional

from megabull_agent import client as mb_client
from megabull_agent.client import MegaBullAPIError

# Default reference price (INR) used ONLY if a live price is unavailable and
# the market data feed returns 0. Marked clearly as a simulation fallback.
FALLBACK_REFERENCE_PRICE: float = 1000.0

# Realistic per-symbol fallback prices (INR), sourced from the Stage 4 mock
# universe (market-cap/typical NSE levels). Used only for quantity estimation
# when MegaBull's live lastPrice feed is 0 (e.g. outside market hours).
FALLBACK_PRICES: Dict[str, float] = {
    "RELIANCE": 2900.0, "HDFCBANK": 1650.0, "TCS": 3900.0, "INFY": 1450.0,
    "ITC": 430.0, "ASIANPAINT": 2900.0, "LT": 3800.0, "BHARTIARTL": 1450.0,
    "TITAN": 3800.0, "HINDUNILVR": 2400.0, "BAJFINANCE": 7000.0, "DLF": 1050.0,
    "DIXON": 8500.0, "TATAPOWER": 430.0,
    "SUNPHARMA": 1700.0, "CIPLA": 1550.0, "TATAMOTORS": 950.0, "MARUTI": 12500.0,
    "SBIN": 820.0, "POWERGRID": 330.0,
}

# ---------------------------------------------------------------------------
# Persistent instrument cache.
# MegaBull's instrument list is served from a public S3 CSV that intermittently
# times out. We download it with retry, persist to data/megabull_instruments.csv,
# and fall back to the cached file if a later download fails - so symbol ->
# token resolution NEVER blocks on a flaky network.
# ---------------------------------------------------------------------------
INSTRUMENT_CACHE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "megabull_instruments.csv"
)
_INSTRUMENT_MAP_CACHE: Dict[str, Dict[str, Any]] | None = None


def _write_cache(rows: List[Dict[str, Any]]) -> None:
    try:
        os.makedirs(os.path.dirname(INSTRUMENT_CACHE_FILE), exist_ok=True)
        keys = ("tradingSymbol", "instrumentName", "instrumentToken")
        with open(INSTRUMENT_CACHE_FILE, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
    except Exception:
        pass  # cache write is best-effort; never break execution on it


def _read_cache() -> List[Dict[str, Any]]:
    if not os.path.exists(INSTRUMENT_CACHE_FILE):
        return []
    try:
        with open(INSTRUMENT_CACHE_FILE, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _load_instrument_map(refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """symbol(upper) -> instrument dict, from API with retry + CSV fallback."""
    global _INSTRUMENT_MAP_CACHE
    if _INSTRUMENT_MAP_CACHE is not None and not refresh:
        return _INSTRUMENT_MAP_CACHE

    rows: List[Dict[str, Any]] = []
    for attempt in range(3):
        try:
            rows = mb_client.list_instruments() or []
            if rows:
                break
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

    if not rows:
        rows = _read_cache()  # flaky S3? use last known-good list

    instrument_map: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        sym = str(r.get("tradingSymbol", "")).strip().upper()
        if sym:
            instrument_map[sym] = r

    if rows:
        _write_cache(rows)  # persist a good download for future runs
    _INSTRUMENT_MAP_CACHE = instrument_map
    return instrument_map


def megabull_connected() -> bool:
    """True if the MegaBull API is reachable and authenticated."""
    try:
        prof = mb_client.get_profile()
        return bool(prof)
    except Exception:
        return False


def check_connection_status() -> str:
    """Human-readable connection status for the Streamlit sidebar."""
    try:
        prof = mb_client.get_profile()
        name = f"{prof.get('firstName', '')} {prof.get('lastName', '')}".strip() or "trader"
        bal = prof.get("virtualMoneyLeft", prof.get("virtualMoney", "?"))
        return f"Connected as {name} - virtual balance INR {bal}"
    except MegaBullAPIError as exc:
        return f"Not connected: {str(exc)[:120]}"
    except Exception as exc:
        return f"Not connected: {type(exc).__name__}: {str(exc)[:120]}"


def _live_price(symbol: str) -> float:
    """Best-effort reference price for a symbol (0.0 if unavailable)."""
    try:
        inst = _load_instrument_map().get(symbol.strip().upper())
        if not inst:
            return 0.0
        token = inst.get("instrumentToken")
        for w in mb_client.get_marketwatch() or []:
            if str(w.get("instrumentToken")) == str(token):
                p = float(w.get("lastPrice") or 0.0)
                if p > 0:
                    return p
    except Exception:
        pass
    return 0.0


def _resolve_quantity(weight_pct: float, investable: float, symbol: str) -> int:
    """Compute BUY quantity for a symbol.

    qty = (allocation of investable amount) / unit price.
    Uses live lastPrice when > 0, else FALLBACK_REFERENCE_PRICE.
    """
    alloc = investable * (weight_pct / 100.0)
    price = _live_price(symbol) or FALLBACK_PRICES.get(symbol, FALLBACK_REFERENCE_PRICE)
    qty = int(alloc // max(price, 1e-9))
    return max(qty, 0)


def executeInvestment(approved_recommendations: List[Dict[str, Any]],
                      investable_amount: float,
                      dry_run: bool = False) -> Dict[str, Any]:
    """Place BUY orders on the MegaBull simulator for approved recommendations.

    Parameters
    ----------
    approved_recommendations : list of dicts, each with:
        ticker, name, kind, quantity (int), order_type, duration, price
        (ticker must be a symbol MegaBull can resolve, e.g. "RELIANCE").
    investable_amount : float (INR to deploy this round).
    dry_run : bool - if True, resolve + compute quantities but DO NOT call the
        order API (used by tests and by the UI "preview" path). Default False.

    Returns
    -------
    {"status": "executed" | "partial" | "failed" | "dry_run",
     "orders": [ {ticker, qty, order_type, duration, api_result: {...}} ],
     "message": str}
    """
    if not megabull_connected():
        return {
            "status": "failed",
            "orders": [],
            "message": "MegaBull is not connected. Run check_connection_status() first. "
                       "No orders were placed.",
        }

    orders: List[Dict[str, Any]] = []
    errors: List[str] = []

    for rec in approved_recommendations:
        ticker = str(rec.get("ticker", "")).strip().upper()
        # ---- resolve the symbol FIRST using the persistent instrument map.
        # Fund/bond tickers like HDFC-LIQ and SBI-CORP-BOND are mocked and are
        # NOT on MegaBull's equity exchange; skip them with a clear message
        # instead of a hard failure. Only real MegaBull symbols place orders.
        inst = _load_instrument_map().get(ticker)
        if not inst:
            errors.append(
                f"{ticker}: not tradable on MegaBull (no instrument token). Skipped."
            )
            continue
        token = str(inst.get("instrumentToken", "")).strip()
        if not token:
            errors.append(f"{ticker}: instrument has no token. Skipped.")
            continue

        # reconstruct quantity from amount if caller left it 0 (per weight)
        qty = int(rec.get("quantity") or 0)
        if qty <= 0:
            qty = _resolve_quantity(
                float(rec.get("weight_pct", 0.0)),
                investable_amount,
                ticker,
            )
        if qty <= 0:
            errors.append(f"{ticker}: quantity computes to 0 (price too high or "
                          f"allocation too small) - skipped.")
            continue

        order_type = str(rec.get("order_type") or "MKT").upper()
        duration = str(rec.get("duration") or "CNC").upper()
        price = float(rec.get("price") or 0.0) or None
        if price is None:
            price = _live_price(ticker) or None

        if dry_run:
            orders.append({"ticker": ticker, "qty": qty,
                           "order_type": order_type, "duration": duration,
                           "api_result": {"dry_run": True, "note": "dry-run only; no order placed"}})
        else:
            # MKT orders need a reference price even when the live feed shows 0
            # (e.g. outside market hours). Fall back to FALLBACK_PRICES so the
            # order can actually be placed instead of failing with
            # "MegaBull requires a reference price".
            if order_type == "MKT" and price is None:
                price = FALLBACK_PRICES.get(ticker, FALLBACK_REFERENCE_PRICE)
            try:
                result = mb_client.place_order(
                    instrument_token=token,
                    qty=qty,
                    side="BUY",
                    order_type=order_type,
                    duration=duration,
                    price=price,
                )
                orders.append({"ticker": ticker, "qty": qty,
                               "order_type": order_type, "duration": duration,
                               "api_result": result})
            except MegaBullAPIError as exc:
                errors.append(f"{ticker}: {str(exc)}")
            except TypeError as exc:
                errors.append(f"{ticker}: bad args ({exc})")
            except Exception as exc:
                errors.append(f"{ticker}: {type(exc).__name__}: {exc}")

    if dry_run:
        status = "dry_run"
    elif orders and not errors:
        status = "executed"
    elif orders:
        status = "partial"
    else:
        status = "failed"

    return {
        "status": status,
        "orders": orders,
        "message": (
            "Placed " + str(len(orders)) + " MegaBull order(s). "
            + ("; ".join(errors))
        ),
    }


# ---------------------------------------------------------------------------
# SELL execution - mirrors executeInvestment but places SELL orders.
# ---------------------------------------------------------------------------
def executeSellOrders(sell_requests: List[Dict[str, Any]],
                      dry_run: bool = False) -> Dict[str, Any]:
    """Place SELL orders on the MegaBull simulator for specified instruments.

    Parameters
    ----------
    sell_requests : list of dicts, each with:
        ticker, quantity (int), order_type (default "MKT"), duration (default "CNC"),
        price (optional float).
    dry_run : bool - if True, resolve + validate but DO NOT call the order API.

    Returns
    -------
    {"status": "executed" | "partial" | "failed" | "dry_run",
     "orders": [ {ticker, qty, order_type, duration, api_result: {...}} ],
     "message": str}
    """
    if not megabull_connected():
        return {
            "status": "failed",
            "orders": [],
            "message": "MegaBull is not connected. No SELL orders were placed.",
        }

    orders: List[Dict[str, Any]] = []
    errors: List[str] = []

    for req in sell_requests:
        ticker = str(req.get("ticker", "")).strip().upper()
        inst = _load_instrument_map().get(ticker)
        if not inst:
            errors.append(
                f"{ticker}: not tradable on MegaBull (no instrument token). Skipped."
            )
            continue
        token = str(inst.get("instrumentToken", "")).strip()
        if not token:
            errors.append(f"{ticker}: instrument has no token. Skipped.")
            continue

        qty = int(req.get("quantity", 0))
        if qty <= 0:
            errors.append(f"{ticker}: SELL quantity must be > 0. Skipped.")
            continue

        order_type = str(req.get("order_type") or "MKT").upper()
        duration = str(req.get("duration") or "CNC").upper()
        price = float(req.get("price") or 0.0) or None
        if price is None:
            price = _live_price(ticker) or None

        if dry_run:
            orders.append({"ticker": ticker, "qty": qty, "side": "SELL",
                           "order_type": order_type, "duration": duration,
                           "api_result": {"dry_run": True, "note": "dry-run only; no SELL order placed"}})
        else:
            if order_type == "MKT" and price is None:
                price = FALLBACK_PRICES.get(ticker, FALLBACK_REFERENCE_PRICE)
            try:
                result = mb_client.place_order(
                    instrument_token=token,
                    qty=qty,
                    side="SELL",
                    order_type=order_type,
                    duration=duration,
                    price=price,
                )
                orders.append({"ticker": ticker, "qty": qty, "side": "SELL",
                               "order_type": order_type, "duration": duration,
                               "api_result": result})
            except MegaBullAPIError as exc:
                errors.append(f"{ticker}: {str(exc)}")
            except TypeError as exc:
                errors.append(f"{ticker}: bad args ({exc})")
            except Exception as exc:
                errors.append(f"{ticker}: {type(exc).__name__}: {exc}")

    if dry_run:
        status = "dry_run"
    elif orders and not errors:
        status = "executed"
    elif orders:
        status = "partial"
    else:
        status = "failed"

    return {
        "status": status,
        "orders": orders,
        "message": (
            "Placed " + str(len(orders)) + " SELL order(s). "
            + ("; ".join(errors))
        ),
    }


# ---------------------------------------------------------------------------
# View functions - expose MegaBull portfolio state to the UI.
# ---------------------------------------------------------------------------
def viewOrders() -> Dict[str, Any]:
    """Retrieve all orders (open + executed) from MegaBull.

    Returns
    -------
    {"status": "ok" | "failed", "data": {...}, "message": str}
    """
    if not megabull_connected():
        return {"status": "failed", "data": {}, "message": "MegaBull is not connected."}
    try:
        data = mb_client.list_orders()
        return {"status": "ok", "data": data or {}, "message": "Orders retrieved."}
    except Exception as exc:
        return {"status": "failed", "data": {}, "message": f"Failed to retrieve orders: {exc}"}


def viewPositions() -> List[Dict[str, Any]]:
    """Retrieve current open positions from MegaBull.

    Returns
    -------
    {"status": "ok" | "failed", "data": [...], "message": str}
    """
    if not megabull_connected():
        return {"status": "failed", "data": [], "message": "MegaBull is not connected."}
    try:
        data = mb_client.get_positions()
        return {"status": "ok", "data": data or [], "message": "Positions retrieved."}
    except Exception as exc:
        return {"status": "failed", "data": [], "message": f"Failed to retrieve positions: {exc}"}


def viewHoldings() -> List[Dict[str, Any]]:
    """Retrieve current delivery holdings from MegaBull.

    Returns
    -------
    {"status": "ok" | "failed", "data": [...], "message": str}
    """
    if not megabull_connected():
        return {"status": "failed", "data": [], "message": "MegaBull is not connected."}
    try:
        data = mb_client.get_holdings()
        return {"status": "ok", "data": data or [], "message": "Holdings retrieved."}
    except Exception as exc:
        return {"status": "failed", "data": [], "message": f"Failed to retrieve holdings: {exc}"}


# ---------------------------------------------------------------------------
# Custom / Single Order Placement (BUY or SELL)
# ---------------------------------------------------------------------------
def executeCustomOrder(
    ticker: str,
    qty: int,
    side: str = "BUY",
    order_type: str = "MKT",
    duration: str = "CNC",
    price: Optional[float] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Place a custom single BUY or SELL order on MegaBull."""
    side = side.strip().upper()
    if side == "SELL":
        return executeSellOrders(
            [{"ticker": ticker, "quantity": qty, "order_type": order_type, "duration": duration, "price": price}],
            dry_run=dry_run,
        )

    # For BUY:
    inst = _load_instrument_map().get(ticker.strip().upper())
    if not inst:
        return {"status": "failed", "orders": [], "message": f"{ticker}: not tradable on MegaBull."}
    token = str(inst.get("instrumentToken", "")).strip()
    if not token:
        return {"status": "failed", "orders": [], "message": f"{ticker}: no instrument token."}

    if qty <= 0:
        return {"status": "failed", "orders": [], "message": "Quantity must be > 0."}

    order_type = order_type.upper()
    duration = duration.upper()
    ref_price = price or _live_price(ticker) or FALLBACK_PRICES.get(ticker.strip().upper(), FALLBACK_REFERENCE_PRICE)

    if dry_run:
        return {
            "status": "dry_run",
            "orders": [{"ticker": ticker, "qty": qty, "side": "BUY", "order_type": order_type, "duration": duration}],
            "message": f"Dry-run BUY order for {qty} shares of {ticker}.",
        }

    try:
        res = mb_client.place_order(
            instrument_token=token,
            qty=qty,
            side="BUY",
            order_type=order_type,
            duration=duration,
            price=ref_price if order_type == "MKT" else price,
        )
        return {
            "status": "executed",
            "orders": [{"ticker": ticker, "qty": qty, "side": "BUY", "order_type": order_type, "duration": duration, "api_result": res}],
            "message": f"Successfully placed BUY order for {qty} shares of {ticker}.",
        }
    except Exception as exc:
        return {"status": "failed", "orders": [], "message": f"Failed to place BUY order: {exc}"}
