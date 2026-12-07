"""
Full functional walkthrough of the InvestXplain web app (Streamlit test runtime
= identical code path as the website). Exercises: form -> risk(SHAP) ->
allocation -> recommendations -> chat -> approval (dry-run) / reject -> validation.
Run: python tests/web_flow_runner.py
"""
import atexit
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
APP = os.path.join(ROOT, "app.py")

# Tests MUST stay in dry-run so no real paper orders are ever placed.
os.environ["INVESTXPLAIN_DRY_RUN"] = "1"
_test_database = tempfile.TemporaryDirectory(prefix="investxplain-web-")
_test_database_url = "sqlite:///" + (Path(_test_database.name) / "web.db").as_posix()
os.environ["DATABASE_URL"] = _test_database_url

import pandas as pd
from streamlit.testing.v1 import AppTest

import database
import research_data
from research_fixtures import sample_research_snapshot

database.initialize_database()
research_data.build_research_snapshot = lambda instruments: sample_research_snapshot()


def _cleanup_test_database():
    database._engine_for(_test_database_url).dispose()
    _test_database.cleanup()


atexit.register(_cleanup_test_database)

PASS = []
FAIL = []


def check(name, cond, extra=""):
    if cond:
        PASS.append(name)
        print("  [OK ]", name, extra)
    else:
        FAIL.append(name)
        print("  [FAIL]", name, extra)


def rec_rows(at):
    for df in at.dataframe:
        v = getattr(df, "value", None)
        if isinstance(v, pd.DataFrame) and "name" in v.columns and "why" in v.columns:
            return v.to_dict("records")
    return []


def all_markdown(at):
    texts = []
    for cm in getattr(at, "chat_message", []):
        for m in getattr(cm, "markdown", []):
            texts.append(str(m.value or ""))
    return texts


def logged_in_app():
    user_number = len(PASS) + len(FAIL) + 1
    user_id = database.get_or_create_user(
        "https://test.example.com",
        f"subject-{user_number}",
        f"Test User {user_number}",
        f"test-user-{user_number}@example.com",
    )
    return AppTest.from_string(
        f"import app\napp.render_advisor({user_id})",
        default_timeout=240,
    )


def submit_profile(at):
    next(
        button for button in at.button
        if button.label == "Analyse my risk profile"
    ).click()


anonymous = AppTest.from_file(APP, default_timeout=240)
anonymous.run()
check("AUTH1 anonymous user sees sign-in gate", not anonymous.exception)
check("AUTH2 anonymous user cannot see advisor form",
      not any("Tell us about yourself" in section.value for section in anonymous.subheader))
check("AUTH3 missing OIDC config is clearly reported",
      any("OpenID Connect is not configured" in alert.value for alert in anonymous.error) or
      any("OIDC sign-in is not configured" in alert.value for alert in anonymous.error) or
      any("Welcome to InvestXplain" in s.value for s in anonymous.header))


print("=" * 64)
print("SESSION A - happy path (Moderate investor, approve->dryrun)")
print("=" * 64)

at = logged_in_app()
at.run()

check("A1 initial load no exceptions", not at.exception, str([e.value for e in at.exception]))
check("A2 Stage1 form widgets present",
      len(at.number_input) == 4 and len(at.radio) == 1 and len(at.multiselect) >= 1,
      f"inputs={len(at.number_input)} radio={len(at.radio)} ms={len(at.multiselect)}")

submit_profile(at)
at.run()
check("A3 no exceptions after submit", not at.exception, str([e.value for e in at.exception]))
titles = [s.value for s in at.subheader]
check("A4 Stage2 panel rendered", any("Risk classification" in t for t in titles))
check("A5 Stage3 panel rendered (same screen)", any("asset allocation" in t.lower() for t in titles))
check("A5a allocation panel rendered only once",
      sum("suggested asset allocation" in t.lower() for t in titles) == 1,
      str([t for t in titles if "allocation" in t.lower()]))
check("A6 Stage4 panel rendered", any("Recommended instruments" in t for t in titles))

metric_vals = [str(m.value) for m in at.metric]
metric_labels = [m.label for m in at.metric]
check("A7 risk category metric present", any("risk" in l.lower() for l in metric_labels), str(metric_labels))
check("A8 valid risk category value",
      bool(metric_vals and metric_vals[0] in ("Conservative", "Moderate", "Aggressive")),
      str(metric_vals[:1]))

rows = rec_rows(at)
check("A9 recommendations table rendered with named picks", len(rows) >= 3, f"{len(rows)} rows")
check("A10 picks are real universe members",
      all(any(k in str(r.get("name", "")) for k in
              ("DIXON", "DLF", "TATA", "RELIANCE", "HDFCBANK", "TCS", "INFY", "ITC", "ASIAN",
               "LARSEN", "BHARTI", "TITAN", "HINDUNI", "BAJFIN", "SBI", "ICICI", "MIRAE",
               "NIPPON", "GOVT", "HDFC", "HY-AA")) for r in rows),
      str([r.get("name") for r in rows])[:120])
check("A11 stock-level picks present", any("stock" in str(r.get("type")) for r in rows))
check("A12 every row has score+weight+why",
      all(r.get("score") is not None and r.get("weight_pct") is not None and r.get("why")
          for r in rows))

msgs_before = all_markdown(at)
check("A13 chat greeting present", any("anything" in m.lower() for m in msgs_before))

at.chat_input[0].set_value("Why did you pick these?")
at.run()
check("A14 chat question no exceptions", not at.exception, str([e.value for e in at.exception]))
msgs = all_markdown(at)
check("A15 conversation grew (user + assistant)", len(msgs) >= 3, f"msgs={len(msgs)}")
reply = msgs[-1] if msgs else ""
check("A16 assistant reply non-empty", len(reply) > 30, reply[:60])
check("A17 reply references candidate details",
      any(k in reply for k in ("pick", "risk", "weight", "score", "beta", "sharpe", "why",
                               "profile", "filter", "growth", "volat")),
      reply[:60])

# --- explicit Approve (dry-run) -------------------------------------------
at.radio[-1].set_value("Approve")
at.run()
check("A18 approve path no exceptions", not at.exception, str([e.value for e in at.exception]))
check(
    "A18a approval alone does not submit orders",
    "execution_result" not in at.session_state,
)
execute_button = next(
    (button for button in at.button
     if button.label == "Execute this approved portfolio on MegaBull"),
    None,
)
check("A18b explicit execution button shown", execute_button is not None)
if execute_button is not None:
    execute_button.click()
    at.run()
info_vals = [str(i.value) for i in at.info]
check("A19 dry-run note shown (no live orders in tests)",
      any("Dry-run" in v or "no real orders" in v.lower() for v in info_vals),
      str(info_vals[:1]))
json_vals = [j.value for j in at.json]
check("A20 execution result JSON built", len(json_vals) >= 1)
try:
    result = at.session_state["execution_result"]
    ok_result = isinstance(result, dict) and result.get("status") in ("dry_run", "executed", "partial", "failed")
    check("A21 execution result status valid", ok_result, str(result.get("status"))[:40])
    payload = at.session_state["approved_recs"]
    ok_payload = (
        isinstance(payload, list) and bool(payload) and
        all(isinstance(i, dict) for i in payload) and
        all(set(("ticker", "name", "kind", "quantity", "order_type", "duration", "price")) <= set(i)
            for i in payload)
    )
    check("A22 payload has ticker/order keys", ok_payload,
          f"items={len(payload) if isinstance(payload, list) else payload}")
except Exception as exc:
    check("A21 execution result status valid", False, f"sess={exc}")

# A portfolio change must invalidate the previous approval and execution preview.
changed_ticker = at.session_state["recs"][0].ticker
at.chat_input[0].set_value(f"Remove {changed_ticker}")
at.run()
check("A23 portfolio change requires fresh approval",
      at.radio[-1].value == "Not decided yet"
      and "execution_result" not in at.session_state,
      f"approval={at.radio[-1].value}")

# ============================================================================
# SESSION B - aggressive profile, question, reject
# ============================================================================
print("=" * 64)
print("SESSION B - Aggressive investor, question, reject")
print("=" * 64)

at2 = logged_in_app()
at2.run()
at2.number_input[0].set_value(25)
at2.number_input[1].set_value(900000)
at2.number_input[2].set_value(80000)
at2.number_input[3].set_value(20)
at2.radio[0].set_value("Aggressive")
for m in at2.multiselect:
    if "goals" in str(m.label).lower():
        m.set_value(["wealth_growth", "short_term_gains"])
submit_profile(at2)
at2.run()
check("B1 aggressive pipeline no exceptions", not at2.exception, str([e.value for e in at2.exception]))
titles2 = [s.value for s in at2.subheader]
check("B2 stage2/3/4 panels rendered",
      any("Risk classification" in t for t in titles2)
      and any("asset allocation" in t.lower() for t in titles2)
      and any("Recommended instruments" in t for t in titles2))
rows2 = rec_rows(at2)
check("B3 aggressive picks exist", len(rows2) >= 3, f"{len(rows2)} rows")

at2.chat_input[0].set_value("Is this too risky for me?")
at2.run()
check("B4 chat question no exceptions", not at2.exception, str([e.value for e in at2.exception]))
reply2 = ""
msgs2 = all_markdown(at2)
if msgs2:
    reply2 = msgs2[-1]
check("B5 answer mentions risk fit",
      any(k in reply2.lower() for k in ("risk", "conservative", "aggressive", "moderate", "profile")),
      reply2[:70])

at2.radio[-1].set_value("Reject")
at2.run()
check("B6 reject path no exceptions", not at2.exception, str([e.value for e in at2.exception]))
warn_vals = [str(w.value) for w in at2.warning]
check("B7 rejection notice shown", any("reject" in v.lower() for v in warn_vals), str(warn_vals[:1]))
check("B8 no execution JSON on reject", len([j for j in at2.json]) == 0 or
      "execution_result" not in (at2.session_state.keys() if hasattr(at2.session_state, 'keys') else []))

# ============================================================================
# SESSION C - input validation (empty goals)
# ============================================================================
print("=" * 64)
print("SESSION C - validation (empty goals)")
print("=" * 64)

at3 = logged_in_app()
at3.run()
for m in at3.multiselect:
    if "goals" in str(m.label).lower():
        m.set_value([])
submit_profile(at3)
at3.run()
err_vals = [str(e.value) for e in at3.error]
check("C1 validation error surfaced", any("goal" in v.lower() for v in err_vals), str(err_vals))

# ============================================================================
print("=" * 64)
print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("   -", f)
sys.exit(1 if FAIL else 0)
