"""
agent.py - Intent parsing + tool selection + reply loop for the
MegaBull trading agent.

Two modes:
  MODE A (default, no API key needed for the LLM): rule-based regex
    matching over simple commands. Works fully offline, zero external
    LLM calls.
  MODE B (optional): if ANTHROPIC_API_KEY or OPENAI_API_KEY is present
    in .env, use LLM tool-calling for more flexible, conversational
    instructions. The LLM only ever selects and calls tools.py
    functions - it never fabricates a trade confirmation or invents
    numbers. Every reply below is built from the literal tool result,
    not a paraphrase.
"""

import inspect
import os
import re
from typing import Any, Callable, Dict, List, Optional

import tools
from client import MegaBullAPIError

# ---------------------------------------------------------------------------
# Tool registry (shared by both modes)
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "buy_stock": tools.buy_stock,
    "sell_stock": tools.sell_stock,
    "modify_pending_order": tools.modify_pending_order,
    "cancel_order": tools.cancel_order,
    "cancel_multiple_orders": tools.cancel_multiple_orders,
    "check_portfolio": tools.check_portfolio,
    "check_orders": tools.check_orders,
    "check_balance": tools.check_balance,
    "check_marketwatch": tools.check_marketwatch,
    "search_instruments": tools.search_instruments,
    "get_virtual_money_report": tools.get_virtual_money_report,
    "get_monthly_pl_report": tools.get_monthly_pl_report,
    "get_day_pl_report": tools.get_day_pl_report,
}


class ToolResult:
    """Wraps a tool call outcome so main.py can render it consistently."""

    def __init__(self, tool_name: str, args: Dict[str, Any], success: bool,
                 data: Any = None, error: Optional[str] = None):
        self.tool_name = tool_name
        self.args = args
        self.success = success
        self.data = data
        self.error = error

    def format(self) -> str:
        header = f"[tool called: {self.tool_name}({_format_args(self.args)})]"
        if self.success:
            return f"{header}\nresult: {self.data}"
        return f"{header}\nerror: {self.error}"


def _format_args(args: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def run_tool(tool_name: str, **kwargs: Any) -> ToolResult:
    """Call a registered tool by name and capture its literal result or
    error. This is the single choke point both MODE A and MODE B use,
    so the agent can never report a result it didn't actually get back
    from the tool layer."""
    func = TOOL_FUNCTIONS.get(tool_name)
    if func is None:
        return ToolResult(tool_name, kwargs, success=False, error=f"Unknown tool '{tool_name}'.")
    try:
        result = func(**kwargs)
        return ToolResult(tool_name, kwargs, success=True, data=result)
    except MegaBullAPIError as exc:
        return ToolResult(tool_name, kwargs, success=False, error=str(exc))
    except TypeError as exc:
        return ToolResult(tool_name, kwargs, success=False, error=f"Bad arguments: {exc}")


# ---------------------------------------------------------------------------
# MODE A - rule-based intent matching (default, fully offline)
# ---------------------------------------------------------------------------

_PRICE_SUFFIX = r"(?:\s+(?:at|@)\s+(\d+(?:\.\d+)?))?"
_BUY_RE = re.compile(
    r"^\s*buy\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)" + _PRICE_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_SELL_RE = re.compile(
    r"^\s*sell\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)" + _PRICE_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_TRIGGER_SUFFIX = r"\s+(?:at\s+|@\s*)?(\d+(?:\.\d+)?)"
_BUY_LIMIT_RE = re.compile(
    r"^\s*buy\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)\s+limit" + _TRIGGER_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_SELL_LIMIT_RE = re.compile(
    r"^\s*sell\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)\s+limit" + _TRIGGER_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_BUY_STOP_RE = re.compile(
    r"^\s*buy\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)\s+(?:stop|trigger)" + _TRIGGER_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_SELL_STOP_RE = re.compile(
    r"^\s*sell\s+(\d+)\s+(?:shares?\s+of\s+)?([a-zA-Z0-9&._-]+)\s+(?:stop|trigger)" + _TRIGGER_SUFFIX + r"\s*$",
    re.IGNORECASE,
)
_MODIFY_ORDER_RE = re.compile(r"^\s*modify\s+order\s+(\d+)\s+(.+)$", re.IGNORECASE)
_MODIFY_FIELD_RE = re.compile(
    r"(qty|quantity|price|trigger_price|triggerprice|duration|order_type|ordertype|side|type)"
    r"\s+([\w.]+)",
    re.IGNORECASE,
)
_CANCEL_MULTI_RE = re.compile(r"^\s*cancel\s+orders\s+([\d,\s]+)$", re.IGNORECASE)
_SELL_ALL_HOLDINGS_RE = re.compile(
    r"^\s*(?:(?:i\s+want\s+to|please)\s+)?(?:sell|liquidate)\s+(?:the\s+)?all\s+"
    r"(?:(?:my\s+)?(?:stock|stocks|share|shares)"
    r"(?:\s+holdings?)?|(?:my\s+)?holdings?)\s*[.!]?\s*$",
    re.IGNORECASE,
)
_CONFIRM_SELL_ALL = "confirm sell all"
_CANCEL_SELL_ALL = "cancel sell all"
_PORTFOLIO_RE = re.compile(r"^\s*(show|check)\s+my\s+portfolio\s*$", re.IGNORECASE)
_ORDERS_RE = re.compile(r"^\s*(show|check)\s+my\s+orders\s*$", re.IGNORECASE)
_BALANCE_RE = re.compile(
    r"^\s*(show|check)\s+my\s+(balance|profile)\s*$", re.IGNORECASE
)
_CANCEL_RE = re.compile(r"^\s*cancel\s+order\s+(\d+)\s*$", re.IGNORECASE)
_MARKETWATCH_RE = re.compile(r"^\s*(show|check)\s+my\s+marketwatch\s*$", re.IGNORECASE)
_SEARCH_RE = re.compile(r"^\s*(search|find)\s+(?:for\s+)?(.+)$", re.IGNORECASE)
_MONTHLY_REPORT_RE = re.compile(
    r"^\s*monthly\s+report\s+(\d{1,2})\s+(\d{4})\s*$", re.IGNORECASE
)
_DAY_REPORT_RE = re.compile(
    r"^\s*day\s+report\s+(\d{4}-\d{2}-\d{2})\s*$", re.IGNORECASE
)
_VIRTUAL_REPORT_RE = re.compile(
    r"^\s*virtual\s+report\s+(\d{4}-\d{2}-\d{2})\s+(\d{4}-\d{2}-\d{2})\s*$", re.IGNORECASE
)
_pending_sell_all: Optional[List[Dict[str, Any]]] = None


def rule_based_route(user_input: str) -> Optional[ToolResult]:
    """Try to match user_input against known rule-based patterns and, if
    matched, execute the corresponding tool. Returns None if nothing
    matched (caller should fall back to help text or MODE B)."""
    text = user_input.strip()

    match = _BUY_LIMIT_RE.match(text)
    if match:
        qty, symbol, price = int(match.group(1)), match.group(2), float(match.group(3))
        return run_tool(
            "buy_stock", symbol=symbol, quantity=qty, order_type="LIMIT", price=price
        )

    match = _SELL_LIMIT_RE.match(text)
    if match:
        qty, symbol, price = int(match.group(1)), match.group(2), float(match.group(3))
        return run_tool(
            "sell_stock", symbol=symbol, quantity=qty, order_type="LIMIT", price=price
        )

    match = _BUY_STOP_RE.match(text)
    if match:
        qty, symbol, trigger = int(match.group(1)), match.group(2), float(match.group(3))
        return run_tool(
            "buy_stock", symbol=symbol, quantity=qty, order_type="SL",
            price=trigger, trigger_price=trigger,
        )

    match = _SELL_STOP_RE.match(text)
    if match:
        qty, symbol, trigger = int(match.group(1)), match.group(2), float(match.group(3))
        return run_tool(
            "sell_stock", symbol=symbol, quantity=qty, order_type="SL",
            price=trigger, trigger_price=trigger,
        )

    match = _BUY_RE.match(text)
    if match:
        qty, symbol, price = int(match.group(1)), match.group(2), match.group(3)
        kwargs = {"symbol": symbol, "quantity": qty}
        if price is not None:
            kwargs["price"] = float(price)
        return run_tool("buy_stock", **kwargs)

    match = _SELL_RE.match(text)
    if match:
        qty, symbol, price = int(match.group(1)), match.group(2), match.group(3)
        kwargs = {"symbol": symbol, "quantity": qty}
        if price is not None:
            kwargs["price"] = float(price)
        return run_tool("sell_stock", **kwargs)

    if _PORTFOLIO_RE.match(text):
        return run_tool("check_portfolio")

    if _ORDERS_RE.match(text):
        return run_tool("check_orders")

    if _BALANCE_RE.match(text):
        return run_tool("check_balance")

    if _MARKETWATCH_RE.match(text):
        return run_tool("check_marketwatch")

    match = _CANCEL_MULTI_RE.match(text)
    if match:
        order_ids = [int(x) for x in re.findall(r"\d+", match.group(1))]
        return run_tool("cancel_multiple_orders", order_ids=order_ids)

    match = _CANCEL_RE.match(text)
    if match:
        return run_tool("cancel_order", order_id=int(match.group(1)))

    match = _MODIFY_ORDER_RE.match(text)
    if match:
        order_id = int(match.group(1))
        fields_text = match.group(2)
        fields: Dict[str, Any] = {}
        _field_alias = {
            "quantity": "qty",
            "triggerprice": "trigger_price",
            "ordertype": "order_type",
            "type": "side",
        }
        for fmatch in _MODIFY_FIELD_RE.finditer(fields_text):
            key = fmatch.group(1).lower()
            key = _field_alias.get(key, key)
            value = fmatch.group(2)
            if key in ("qty",):
                fields[key] = int(value)
            elif key in ("price", "trigger_price"):
                fields[key] = float(value)
            else:
                fields[key] = value
        if not fields:
            return ToolResult(
                "modify_pending_order", {"order_id": order_id}, success=False,
                error="No recognized fields to modify. Use e.g. 'modify order 101 qty 20 price 2550'.",
            )
        return run_tool("modify_pending_order", order_id=order_id, **fields)

    match = _MONTHLY_REPORT_RE.match(text)
    if match:
        month, year = int(match.group(1)), int(match.group(2))
        return run_tool("get_monthly_pl_report", month=month, year=year)

    match = _DAY_REPORT_RE.match(text)
    if match:
        return run_tool("get_day_pl_report", date=match.group(1))

    match = _VIRTUAL_REPORT_RE.match(text)
    if match:
        return run_tool(
            "get_virtual_money_report", start_date=match.group(1), end_date=match.group(2)
        )

    match = _SEARCH_RE.match(text)
    if match:
        return run_tool("search_instruments", query=match.group(2))

    return None


RULE_BASED_HELP = (
    "I didn't understand that. Try commands like:\n"
    "\n"
    "Market orders (execute immediately at current market price):\n"
    "  buy 10 TCS\n"
    "  buy 10 TCS at 3500          (reference price only - used if symbol has no live\n"
    "                               marketwatch price; does NOT set your fill price)\n"
    "  sell 5 shares of Infosys\n"
    "  sell 5 Infosys @ 1500\n"
    "  sell all stocks        (preview first; type CONFIRM SELL ALL to submit)\n"
    "\n"
    "Limit orders (only fill at your price or better; sit pending otherwise):\n"
    "  buy 10 TCS limit 3500       (buys at 3500 or lower)\n"
    "  sell 10 TCS limit 3500      (sells at 3500 or higher)\n"
    "\n"
    "Stop / trigger orders (sit pending until price reaches your trigger, then\n"
    "fire as a market order - use for 'buy/sell when it hits X'):\n"
    "  buy 10 TCS stop 3500\n"
    "  sell 10 TCS trigger 2000\n"
    "\n"
    "Order management:\n"
    "  show my orders\n"
    "  cancel order 101\n"
    "  cancel orders 101 102 103\n"
    "  modify order 101 qty 20 price 2550\n"
    "  modify order 101 trigger_price 2600\n"
    "\n"
    "Account / research:\n"
    "  show my portfolio\n"
    "  check my balance\n"
    "  show my marketwatch\n"
    "  search Reliance\n"
    "  monthly report 6 2026\n"
    "  day report 2026-06-19\n"
    "  virtual report 2026-05-31 2026-06-19\n"
    "  quit"
)


# ---------------------------------------------------------------------------
# MODE B - optional LLM tool-calling
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a routing layer for a paper-trading agent. Your ONLY job is to "
    "pick the single best tool to call for the user's instruction and supply "
    "correct arguments. You must NEVER state a trade confirmation, balance, "
    "price, or any numeric result yourself - only call a tool. If the "
    "instruction is unclear or matches no tool, ask a brief clarifying "
    "question instead of calling a tool."
)

_PY_TYPE_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    List[int]: "array",
}


def _param_json_type(annotation: Any) -> str:
    if annotation in _PY_TYPE_TO_JSON:
        return _PY_TYPE_TO_JSON[annotation]
    origin = getattr(annotation, "__origin__", None)
    if origin in (list, List):
        return "array"
    args = getattr(annotation, "__args__", None)
    if args:
        for arg in args:
            if arg in _PY_TYPE_TO_JSON:
                return _PY_TYPE_TO_JSON[arg]
    return "string"


def _build_tool_schema(name: str, func: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(func)
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self",) or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        properties[pname] = {"type": _param_json_type(param.annotation)}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    description = (func.__doc__ or name).strip().split("\n")[0]
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def build_tool_schemas() -> List[Dict[str, Any]]:
    return [_build_tool_schema(name, func) for name, func in TOOL_FUNCTIONS.items()]


def detect_llm_provider() -> Optional[str]:
    """Return 'anthropic', 'openai', or None based on which key is set."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return None


def _llm_route_anthropic(user_input: str) -> Any:
    import anthropic

    client_llm = anthropic.Anthropic()
    tool_schemas = [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in build_tool_schemas()
    ]
    response = client_llm.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        max_tokens=512,
        system=SYSTEM_PROMPT,
        tools=tool_schemas,
        messages=[{"role": "user", "content": user_input}],
    )
    for block in response.content:
        if block.type == "tool_use":
            return {"tool_name": block.name, "args": block.input}
        if block.type == "text" and block.text.strip():
            return {"text": block.text.strip()}
    return {"text": "I'm not sure how to help with that."}


def _llm_route_openai(user_input: str) -> Any:
    from openai import OpenAI

    client_llm = OpenAI()
    tool_schemas = [
        {"type": "function", "function": t} for t in build_tool_schemas()
    ]
    response = client_llm.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
        tools=tool_schemas,
    )
    message = response.choices[0].message
    if message.tool_calls:
        import json as _json

        call = message.tool_calls[0]
        args = _json.loads(call.function.arguments or "{}")
        return {"tool_name": call.function.name, "args": args}
    return {"text": (message.content or "I'm not sure how to help with that.").strip()}


def llm_route(user_input: str, provider: str) -> ToolResult:
    """Ask the LLM which tool to call, execute it, and return the literal
    ToolResult. If the LLM asks a clarifying question instead of calling
    a tool, that text is surfaced as-is (not treated as a tool result)."""
    if provider == "anthropic":
        decision = _llm_route_anthropic(user_input)
    elif provider == "openai":
        decision = _llm_route_openai(user_input)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")

    if "tool_name" in decision:
        return run_tool(decision["tool_name"], **decision["args"])
    # LLM declined to call a tool - wrap its clarifying text as a
    # non-tool "result" so main.py can print it uniformly.
    return ToolResult("llm_clarification", {}, success=True, data=decision["text"])


# ---------------------------------------------------------------------------
# Unified entry point used by main.py
# ---------------------------------------------------------------------------

def handle_message(user_input: str, provider: Optional[str]) -> str:
    """Route a single user message to MODE A or MODE B and return the
    formatted reply string (always derived from a literal tool result)."""
    global _pending_sell_all
    text = user_input.strip()
    normalized_text = text.rstrip(".!").strip().lower()

    if _SELL_ALL_HOLDINGS_RE.match(text):
        try:
            plan = tools.preview_sell_all_stock_holdings()
        except MegaBullAPIError as exc:
            _pending_sell_all = None
            return f"[sell-all preview failed: {exc}]"
        if not plan:
            _pending_sell_all = None
            return "No delivery stock holdings were found; no orders were placed."
        _pending_sell_all = plan
        lines = [
            "Sell-all preview (delivery holdings only; no orders have been placed):",
            *(
                f"- {holding['symbol']} ({holding['name']}): {holding['quantity']} shares"
                for holding in plan
            ),
            f"To submit these market sell orders, type exactly: {_CONFIRM_SELL_ALL.upper()}",
            f"To discard this preview, type: {_CANCEL_SELL_ALL.upper()}",
        ]
        return "\n".join(lines)

    if _pending_sell_all is not None:
        if normalized_text == _CANCEL_SELL_ALL:
            _pending_sell_all = None
            return "Sell-all preview cancelled. No orders were placed."
        if normalized_text == _CONFIRM_SELL_ALL:
            expected_holdings = _pending_sell_all
            _pending_sell_all = None
            try:
                result = tools.execute_sell_all_stock_holdings(expected_holdings)
            except MegaBullAPIError as exc:
                return f"[sell-all stopped: {exc}]"
            return f"Sell-all result: {result}"
        _pending_sell_all = None
        if normalized_text in ("yes", "confirm", "do it"):
            return (
                "No orders were placed. For safety, confirm the listed preview by typing "
                f"exactly: {_CONFIRM_SELL_ALL.upper()}"
            )

    if user_input.strip().lower() in ("help", "?"):
        return RULE_BASED_HELP

    if provider:
        try:
            result = llm_route(user_input, provider)
            return result.format()
        except Exception as exc:  # pragma: no cover - network/SDK failures
            return f"[LLM routing failed: {exc}]\n" + _rule_based_reply(user_input)

    return _rule_based_reply(user_input)


def _rule_based_reply(user_input: str) -> str:
    result = rule_based_route(user_input)
    if result is None:
        return RULE_BASED_HELP
    return result.format()
