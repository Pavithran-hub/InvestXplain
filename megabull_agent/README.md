# MegaBull Trading Agent

A standalone AI agent for automated **paper trading** via the MegaBull
API (https://api.megabull.in). This is a brand-new, independent
project — it does not reuse or modify any InvestXplain code
(`agent.py`, `sim_client.py`, `sim_service/`, etc.). It only ever
places orders with MegaBull's **virtual money**; there is no path to a
real broker or real funds anywhere in this design.

## Architecture

```
User instruction -> Intent parser (agent.py) -> tool function (tools.py)
                  -> MegaBull client (client.py) -> api.megabull.in
                  -> response -> formatted reply to user
```

- `client.py` — thin REST wrapper, one function per MegaBull endpoint.
- `tools.py` — friendlier agent-facing functions (`buy_stock`,
  `sell_stock`, `check_portfolio`, ...) that resolve trading symbols to
  `instrumentToken`s and call `client.py`.
- `agent.py` — intent parsing: rule-based MODE A (default, offline) and
  optional LLM tool-calling MODE B.
- `main.py` — CLI REPL entry point.

Every reply shows the literal tool that was called and its literal
result — never a paraphrased or invented summary.

## 1. Sign up and get an API key

1. Go to https://trade.megabull.in and sign up / log in.
2. Open **Profile** and generate an API key.
3. Note: keys **expire after 1 month** — regenerate before any demo.

## 2. Set up the project

```bash
cd megabull_agent
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux
```

Edit `.env` and paste your key:

```
MEGABULL_API_KEY=your_real_key_here
```

`.env` is already in `.gitignore` — never commit it, and never paste
your key into chat, logs, or screenshots. If it's ever exposed,
regenerate it immediately.

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

`requests` and `python-dotenv` are required. If you want MODE B
(optional LLM tool-calling), also install one of:

```bash
pip install anthropic     # if using ANTHROPIC_API_KEY
pip install openai        # if using OPENAI_API_KEY
```

and set the corresponding key in `.env`. Leave both blank to run fully
offline in rule-based MODE A.

## 4. Run it

```bash
python main.py
```

On startup the agent calls `get_profile()` once. If your API key is
missing, invalid, or expired, it prints a clear error and exits
instead of failing silently on your first trade attempt. Otherwise it
prints a banner with the active mode and your current virtual balance.

## 5. Example commands to try

```
you> check my balance
you> buy 10 TCS
you> sell 5 shares of Infosys
you> sell all stocks
you> show my portfolio
you> show my orders
you> cancel order 101
you> search Reliance
you> monthly report 6 2026
you> day report 2026-06-19
you> virtual report 2026-05-31 2026-06-19
you> quit
```

MODE A parses these patterns directly with regex — no LLM involved.
If `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set in `.env`, the agent
switches to MODE B and can also understand more conversational
phrasing (e.g. "how is my portfolio doing?"), but the LLM only ever
selects one of the `tools.py` functions above — it never invents a
trade confirmation, balance, or price itself.

`sell all stocks` displays a preview of current delivery holdings and places
no orders. To submit the listed market sell orders, type `CONFIRM SELL ALL`
exactly; type `CANCEL SELL ALL` to discard the preview. If holdings change
after the preview, no orders are placed and a fresh preview is required.
Intraday positions are not included.

## Known live-API quirks (discovered via real testing)

The published OpenAPI spec doesn't perfectly match the live behavior of
`https://api.megabull.in`. This agent works around both quirks
automatically:

1. **`GET /api/marketwatch/instruments` returns a CSV download link**,
   not a direct JSON array as documented
   (`{"downloadUrl": "https://...Instrument-default.csv"}`). `client.py`
   transparently follows that URL and parses the CSV so every other
   part of the agent still sees a plain list of
   `{tradingSymbol, instrumentName, instrumentToken}` dicts.
2. **`MKT` (market) orders still require a non-zero `price`**, even
   though the spec's description implies price is only needed for
   `LIMIT` orders. `buy_stock` / `sell_stock` try to auto-fill a price
   from the symbol's `lastPrice` in `GET /api/marketwatch/my` first. If
   that instrument isn't on your marketwatch yet (or the market is
   closed and `lastPrice` is `0`), you'll get a clear error telling you
   to either add the symbol to your watchlist on trade.megabull.in or
   pass an explicit `price=` when calling the tool directly, e.g.:
   ```python
   import tools
   tools.buy_stock("TCS", 1, price=3500.0)
   ```

## Safety notes

- This agent only ever calls MegaBull's paper-trading endpoints
  (`https://api.megabull.in`) with **virtual money**. There is no
  code path, config option, or dependency here that could route an
  order to a real broker or real-money account.
- Quantity and symbol are validated before every buy/sell — invalid
  input fails fast with a clear message instead of sending a malformed
  request.
- The API key is never printed in logs or error messages.

## Relationship to InvestXplain

This MegaBull agent is intentionally separate from InvestXplain's
graded capstone pipeline. It demonstrates the same tool-calling agent
design pointed at a real third-party paper-trading platform, kept in
its own folder so it's clear which code is the core capstone
submission and which is this supplementary proof-of-concept.
