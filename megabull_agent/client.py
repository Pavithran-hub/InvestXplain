"""
client.py - Thin REST wrapper around the MegaBull paper-trading API.

Base URL: https://api.megabull.in
Auth: every request needs header  api-key: <MEGABULL_API_KEY>

This module ONLY talks to MegaBull's virtual/paper-trading endpoints
(https://api.megabull.in). There is no code path here to a real broker
or real-money account.

Field names and response shapes below were confirmed against the
published OpenAPI spec (megabull.in/api/megabull-openapi.json) - see
openapi_summary.txt in the repo root for the extracted reference.
"""

import csv
import io
import os
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.megabull.in"
API_KEY_ENV_VAR = "MEGABULL_API_KEY"
REQUEST_TIMEOUT_SECONDS = 15

VALID_SIDES = ("BUY", "SELL")
VALID_ORDER_TYPES = ("LIMIT", "MKT", "SL")
VALID_DURATIONS = ("MIS", "CNC")


class MegaBullAPIError(Exception):
    """Raised for any non-2xx MegaBull response or network failure.

    Carries a clear, human-readable message. Never includes the raw
    API key.
    """


def mask_api_key(api_key: Optional[str]) -> str:
    """Mask an API key for safe logging, showing only the last 4 chars."""
    if not api_key:
        return "<missing>"
    if len(api_key) <= 4:
        return "*" * len(api_key)
    return "*" * (len(api_key) - 4) + api_key[-4:]


def _get_api_key() -> str:
    api_key = os.getenv(API_KEY_ENV_VAR)
    if not api_key:
        raise MegaBullAPIError(
            f"{API_KEY_ENV_VAR} is not set. Copy .env.example to .env and add your key."
        )
    return api_key


def _headers() -> Dict[str, str]:
    return {"api-key": _get_api_key(), "Content-Type": "application/json"}


def _extract_error_message(response: requests.Response) -> str:
    """Pull a human-readable message out of an ApiErrorResponse body."""
    try:
        data = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    message = data.get("message")
    if isinstance(message, list):
        message = "; ".join(str(m) for m in message)
    return message or data.get("error") or response.text.strip() or f"HTTP {response.status_code}"


def _request(method: str, path: str, **kwargs: Any) -> Any:
    url = f"{BASE_URL}{path}"
    try:
        response = requests.request(
            method, url, headers=_headers(), timeout=REQUEST_TIMEOUT_SECONDS, **kwargs
        )
    except requests.RequestException as exc:
        raise MegaBullAPIError(f"Network error calling {method} {path}: {exc}") from exc

    if not response.ok:
        message = _extract_error_message(response)
        raise MegaBullAPIError(
            f"MegaBull API error {response.status_code} on {method} {path}: {message}"
        )

    if not response.content:
        return None
    try:
        return response.json()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------

def get_profile() -> Dict[str, Any]:
    """GET /api/user/my - account profile, virtual money balance, premium info."""
    return _request("GET", "/api/user/my")


# ---------------------------------------------------------------------------
# Market watch / instruments
# ---------------------------------------------------------------------------

def list_instruments() -> List[Dict[str, Any]]:
    """GET /api/marketwatch/instruments - all tradable instruments
    (tradingSymbol, instrumentName, instrumentToken).

    NOTE: In practice the live API returns {"downloadUrl": "<csv url>"}
    instead of a direct JSON array (this differs from the published
    OpenAPI schema). This function transparently follows that URL and
    parses the CSV so callers always get back a list of dicts with
    tradingSymbol / instrumentName / instrumentToken keys, regardless
    of which shape the API returns.
    """
    data = _request("GET", "/api/marketwatch/instruments")

    if isinstance(data, list):
        return data

    if isinstance(data, dict) and data.get("downloadUrl"):
        return _download_instrument_csv(data["downloadUrl"])

    raise MegaBullAPIError(
        f"Unexpected response shape from /api/marketwatch/instruments: {data!r}"
    )


def _download_instrument_csv(url: str) -> List[Dict[str, Any]]:
    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise MegaBullAPIError(f"Failed to download instrument list from {url}: {exc}") from exc

    if not response.ok:
        raise MegaBullAPIError(
            f"Failed to download instrument list: HTTP {response.status_code}"
        )

    reader = csv.DictReader(io.StringIO(response.text))
    return [dict(row) for row in reader]


def get_marketwatch() -> List[Dict[str, Any]]:
    """GET /api/marketwatch/my - the user's marketwatch list with live prices."""
    return _request("GET", "/api/marketwatch/my")


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------

def place_order(
    instrument_token: str,
    qty: int,
    side: str,
    order_type: str = "MKT",
    duration: str = "CNC",
    price: Optional[float] = None,
    trigger_price: Optional[float] = None,
) -> Dict[str, Any]:
    """POST /api/order/buysell - place a new buy/sell order.

    side: 'BUY' or 'SELL'
    order_type: 'LIMIT' (needs price), 'MKT' (market order), or 'SL' (needs trigger_price)
    duration: 'MIS' (intraday) or 'CNC' (delivery)
    """
    side = side.upper()
    order_type = order_type.upper()
    duration = duration.upper()

    if side not in VALID_SIDES:
        raise MegaBullAPIError(f"Invalid side '{side}'. Must be one of {VALID_SIDES}.")
    if order_type not in VALID_ORDER_TYPES:
        raise MegaBullAPIError(f"Invalid order_type '{order_type}'. Must be one of {VALID_ORDER_TYPES}.")
    if duration not in VALID_DURATIONS:
        raise MegaBullAPIError(f"Invalid duration '{duration}'. Must be one of {VALID_DURATIONS}.")

    body: Dict[str, Any] = {
        "instrumentToken": instrument_token,
        "qty": qty,
        "type": side,
        "duration": duration,
        "orderType": order_type,
    }
    if price is not None:
        body["price"] = price
    if trigger_price is not None:
        body["triggerPrice"] = trigger_price

    return _request("POST", "/api/order/buysell", json=body)


def modify_order(order_id: int, **fields: Any) -> Dict[str, Any]:
    """PUT /api/order/buysell/{orderId} - modify a pending order.

    Accepts the same fields as place_order via keyword arguments, e.g.
    modify_order(101, qty=20, price=2550.0). instrument_token/qty/side/
    order_type/duration should be passed using the OrderRequest field
    names (instrumentToken, qty, type, duration, orderType, price,
    triggerPrice) or their snake_case aliases used by place_order.
    """
    alias_map = {
        "instrument_token": "instrumentToken",
        "side": "type",
        "order_type": "orderType",
        "trigger_price": "triggerPrice",
    }
    body: Dict[str, Any] = {}
    for key, value in fields.items():
        body[alias_map.get(key, key)] = value

    if "type" in body:
        body["type"] = str(body["type"]).upper()
    if "orderType" in body:
        body["orderType"] = str(body["orderType"]).upper()
    if "duration" in body:
        body["duration"] = str(body["duration"]).upper()

    return _request("PUT", f"/api/order/buysell/{order_id}", json=body)


def cancel_orders(order_ids: List[int]) -> List[Dict[str, Any]]:
    """PUT /api/order/bulk/cancel - cancel one or more pending orders by ID."""
    return _request("PUT", "/api/order/bulk/cancel", json=order_ids)


def list_orders() -> Dict[str, Any]:
    """GET /api/order/my - returns {'open': [...], 'executed': [...]} orders."""
    return _request("GET", "/api/order/my")


# ---------------------------------------------------------------------------
# Positions / holdings
# ---------------------------------------------------------------------------

def get_positions() -> List[Dict[str, Any]]:
    """GET /api/position/my - current open positions."""
    return _request("GET", "/api/position/my")


def get_holdings() -> List[Dict[str, Any]]:
    """GET /api/holding/my - current delivery holdings."""
    return _request("GET", "/api/holding/my")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def get_virtual_report(start_date: str, end_date: str) -> Dict[str, Any]:
    """GET /api/report/virtual/{start}/{end} - virtual fund report between
    two dates (yyyy-MM-dd, inclusive)."""
    return _request("GET", f"/api/report/virtual/{start_date}/{end_date}")


def get_monthly_report(month: int, year: int) -> Dict[str, Any]:
    """GET /api/report/monthly/{month}/{year} - month-wise P&L report."""
    return _request("GET", f"/api/report/monthly/{month}/{year}")


def get_day_report(date: str) -> Dict[str, Any]:
    """GET /api/report/monthly/day/{date} - day-wise position/P&L report
    (yyyy-MM-dd)."""
    return _request("GET", f"/api/report/monthly/day/{date}")
