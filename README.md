# InvestXplain — Explainable AI Investment Advisor (Phase 1)

An explainable-AI investment research assistant that profiles a user's
financial risk, explains the classification (SHAP), researches current
available market prices, company data, and news, and ranks suitable
instruments with an evidence-backed score. It then discusses the plan with
the signed-in user and requires an explicit approval and submit action before
handing a payload to MegaBull's simulated paper-trading layer. User profiles
and the latest assessment are saved privately to PostgreSQL.

**Current scope:** Stages 1–6 are wired, including approved simulated
(paper-trading) orders through MegaBull. Performance tracking and the feedback
loop are **explicitly out of scope (Phase 2).**

---

## Tech stack (as required)
| Layer | Tool |
|---|---|
| Frontend | Streamlit + Plotly |
| Authentication | Streamlit OpenID Connect (OIDC) |
| Database | PostgreSQL + SQLAlchemy |
| Orchestration | LangChain |
| Risk model | XGBoost |
| Explainability | SHAP (`TreeExplainer`, exact tree-path attributions) |
| Live research | Yahoo Finance (unofficial), GDELT DOC API, AMFI public NAV feed |
| Local news analysis | Financial headline lexicon; optional local Ollama model |
| Language | Python 3.13+ |

**Why SHAP over LIME?** For tree models, SHAP's `TreeExplainer` returns
*exact* per-feature attributions (no sampling noise) that sum to the model

output minus the base rate — so the waterfall plot is honest and verifiable.
LIME fits a linear surrogate with random neighbourhood sampling, which varies
run-to-run and can be unfaithful for non-linear models (risky when justifying
a money decision). SHAP is also additive, which is exactly what a waterfall
plot needs.

---

## Project layout
```
InvestXplain/
  app.py                     Streamlit entry point + integrated advisor workflow
  auth.py                    OIDC sign-in and local account mapping
  database.py                PostgreSQL accounts, profiles, and row-level security
  stage1_input.py            Guided form -> feature vector (documented encoding)
  stage2_risk.py             XGBoost classifier + SHAP explanation
  stage3_allocation.py       Rule-based equity/debt/cash split
  stage4_recommendation.py   Evidence-backed scoring, ranking, explanations
  research_data.py           Free-source adapters, caching, validation, freshness
  stage5_discussion.py       LangChain discussion + explicit approval gate
  stage6_execution.py        MegaBull connector (resolves symbols, sizes qty, places orders)
  data/                      instruments.csv (mock universe) + megabull_instruments.csv (live cache)
  models/                    Cached XGBoost model + metadata (auto-generated)
  tests/                     pipeline, OIDC/database isolation, and web-flow tests
  .streamlit/secrets.toml.example
  scripts/                   demo_pipeline.py + dump_instruments.py (dev utilities)
  docs/reference/            megabull-openapi.json (MegaBull API reference)
  megabull_agent/            MegaBull client and tools used by the Stage 6 connector
  requirements.txt
  .gitignore
```

---

## Run it
```powershell
cd InvestXplain
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# Configure the PostgreSQL URL and OIDC provider before launching.
Copy-Item .env.example .env
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
streamlit run app.py
```
Authentication uses Streamlit's OIDC integration (Google is shown in the
example configuration); the identity provider handles sign-in and passwords.
Enable user self-registration in the identity provider if new users should be
able to create accounts.
Register `http://localhost:8501/oauth2callback` as an allowed redirect URI with
your provider and replace the example client ID, matching client secret, and
cookie secret in `.streamlit/secrets.toml`. For Google, create a **Web
application** OAuth client in Google Cloud Console → APIs & Services →
Credentials, then copy that client's ID and secret into the file. The
redirect URI must match exactly. A missing/example client secret causes Google
to reject token exchange (`invalid_client`), which otherwise returns users to
the sign-in page; the app now detects placeholder values and displays setup
instructions instead. The app uses the provider's verified identity subject
to associate the account with its data.

The app requires a PostgreSQL database. Set `DATABASE_URL` in `.env` to the
connection URL in `.env.example` format. On startup it creates the account and
investor-profile tables and applies a PostgreSQL row-level security policy so
each signed-in account can only read or update its own profile and latest
assessment. Use a non-superuser database account and keep all credentials in
local secret files or your deployment's secret manager; never commit them.

First run trains the XGBoost model on the synthetic dataset and caches it
under `models/` (subsequent runs load instantly). The research adapters need
no subscription or API key. Yahoo Finance's public endpoints are unofficial
and may be delayed, incomplete, or rate-limited; they are not represented as
real-time exchange feeds. GDELT news coverage and headline-only sentiment are
also incomplete. Use **Refresh online research** to invalidate the local
provider cache.

The recommendation score uses observed fundamentals, valuation, recent price
momentum, historical volatility, profile suitability, and available company
and macro headline sentiment. Each factor is shown with its weight and data
source. Missing/stale price or financial data excludes a stock rather than
substituting values from the original sample universe. Current free public
coverage is not sufficient to rank bonds/T-Bills or mutual funds/ETFs using
comparable yield, expense, return, and risk data; AMFI NAV records are shown
for reference, not presented as fund recommendations. These asset classes
remain explicitly unranked until reliable free data sources are available.

For a free local LLM (no hosted service or API key), install
[Ollama](https://ollama.com/) and pull a model on your machine:
```powershell
ollama pull llama3.2:3b
```
Then add these settings to `.env`:
```text
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```
The same local model powers company-news sentiment analysis and the Stage 5
discussion assistant. The discussion model receives the current researched
recommendations and a short conversation history; it cannot change ranking,
modify the portfolio, or submit MegaBull orders. Trade-related and portfolio
add/remove requests continue to use deterministic, guarded handlers. The
assistant displays which provider is active.

If Ollama is not configured or unavailable, headline analysis uses a clearly
labeled transparent keyword sentiment score, and chat uses deterministic
rule-based answers. As an optional hosted alternative, set `OPENAI_API_KEY`;
that may incur charges. Local Ollama is preferred when both providers are
configured. LLM-generated text is explanatory, not financial advice or a
forecast.

Run the headless test suite (the web-flow and authentication tests use a
temporary SQLite database and do not require a running PostgreSQL server):
```bash
.venv\Scripts\python -m pytest tests\ -q
```

---

## Stage-by-stage notes

### Stage 1 — `stage1_input.py`
`buildUserProfile(form_data) -> pd.DataFrame` (1 row × 11 features).

**Encoding scheme (documented in the module):**
- Numeric: `age`, `income`, `savings`, `investment_horizon_years` (natural units).
- `risk_appetite` → 3 **one-hot** columns (`risk_appetite_Conservative/_Moderate/_Aggressive`).
- `goals` → **multi-hot** flags (`goal_retirement`, `goal_wealth_growth`, `goal_short_term_gains`).
- Derived: `age_invest_horizon_ratio = age / max(horizon, 1)`.

Validation (age>0, income≥0, etc.) raises a `ValueError` of `"; "-joined`
messages that Streamlit splits into `st.error()` calls.

### Stage 2 — `stage2_risk.py`
- `classifyRisk(feature_vector) -> str` — predicts Conservative / Moderate / Aggressive.
- `explainRisk(feature_vector, model) -> dict` — SHAP `TreeExplainer` values for the
  predicted class, returned as a bar/waterfall-ready structure:
  `{predicted_category, class_probabilities, base_value, max_class_idx, contributions[], waterfall, text_summary}`.
- **Synthetic data:** since no real labelled data exist, a documented rule
  (`_rule_based_label`) fabricates demo labels (young+long-horizon → more risk,
  retirement+near-goal → less risk, etc.). Swap in real data by changing only
  `load_training_data()` (the data seam) — no other code changes.

### Stage 3 — `stage3_allocation.py`
`allocateAssets(riskCategory) -> dict` with keys `equity/debt/cash` summing to 100.
Rule table (documented rationale in module):
| Risk | Equity | Debt | Cash |
|---|---|---|---|
| Conservative | 20 | 65 | 15 |
| Moderate | 50 | 40 | 10 |
| Aggressive | 80 | 15 | 5 |

An optimizer can later replace `ASSET_ALLOCATION_RULES` with no caller changes.

### Stage 4 — `stage4_recommendation.py` (core engine)
- `research_data.py` fetches Yahoo Finance daily history and reported company
  metrics, GDELT company/macro headlines, and AMFI's NAV snapshot. Provider
  results have source URLs, timestamps, status, freshness checks, and bounded
  in-process TTL caching.
- `buildRecommendations(risk, allocation, user_profile, research_data)` requires
  fresh price history and usable fundamentals before a stock can rank. It
  applies risk-specific beta/volatility limits and a weighted, missing-data-aware
  score (`SCORE_WEIGHTS`) for fundamentals, valuation, momentum, news,
  stability, and suitability.
- `Recommendation` carries the score breakdown, strengths, risks, recent
  headlines, source references, and a Plotly-ready observed price history.
- Bonds, T-Bills, and mutual funds are not ranked unless free sources provide
  sufficient comparable returns, risk, and other required metrics. AMFI NAV
  alone is not treated as an investment return or recommendation.

### Stage 5 — `stage5_discussion.py`
- `presentRecommendation(recommendations) -> str` — markdown summary.
- `discussRecommendation(user_message, context) -> str` — LangChain
  (`ChatPromptTemplate | ChatOpenAI | StrOutputParser`) with local Ollama
  preferred, optional OpenAI API fallback when configured, and deterministic
  rule-based handling when no LLM is available. Portfolio mutations and trade
  execution remain outside the LLM.
- `requestPermission() -> bool` — explicit Approve / Reject radio gate. Approval
  is **never** inferred from conversational tone, and is cleared whenever the
  profile or proposed portfolio changes.

---

## Stage 6 — simulated execution
After explicit user approval, `app.py` passes the recommendations and available
investment amount to `stage6_execution.executeInvestment`. The execution layer
resolves MegaBull instrument tokens, estimates quantity from each recommendation's
weight when no quantity is supplied, and returns an execution status and order
details. The UI's live-order checkbox controls paper-order placement; setting
`INVESTXPLAIN_DRY_RUN=1` forces a preview without placing orders.

---

## Assumptions (documented)
- **Market:** Indian NSE / INR (MegaBull is an Indian paper-trading platform).
- **Instrument universe is mock data** — illustrative, mutually consistent values
  for the demo; swap via `stage4_recommendation.load_instruments()` / the CSV.
- **Synthetic risk labels** are a stand-in for advisor-provided labels; swap via
  `stage2_risk.load_training_data()`.
- Balanced/hybrid funds are bucketed as equity-class picks (documented simplification).
- Cash is not a scored instrument; it stays as the allocation's liquidity buffer.

## Out of scope (Phase 2)
- Performance tracking, portfolio rebalancing, and the feedback loop.
- Real brokerage connectivity (MegaBull is simulated/paper-trading only).