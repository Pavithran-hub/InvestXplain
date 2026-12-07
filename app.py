"""
app.py - InvestXplain main Streamlit app (Phase 1, Stages 1-6 wired).

Multi-step flow:
  Stage 1 -> guided profile form -> feature vector
  Stages 2+3 -> risk classification + SHAP explanation AND asset allocation
               on the SAME page (side by side), as the spec requires
  Stage 4 -> ranked, explained instrument recommendations (customizable)
  Stage 5 -> present / discuss (Buy, Sell, View, add/remove stock) / explicit approval gate
  Stage 6 -> MegaBull execution (Batch BUY, Custom BUY/SELL, View orders/positions/holdings)

Run: streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

import stage1_input
import stage2_risk
import stage3_allocation
import stage4_recommendation
import stage5_discussion
import auth
import database
from sqlalchemy.exc import SQLAlchemyError


def stage6_status() -> str:
    """Live MegaBull connection status for the sidebar (safe: no secrets)."""
    try:
        import stage6_execution
        return stage6_execution.check_connection_status()
    except Exception as exc:
        return f"Stage 6 unavailable: {type(exc).__name__}"

st.set_page_config(page_title="InvestXplain - Explainable Investment Advisor",
                   page_icon="x", layout="wide")
st.title("InvestXplain - explainable simulated investment advisor")
st.caption("Phase 1 pipeline: profile -> risk + explanation -> allocation -> picks -> approval -> (Stage 6) execution.")


def _sidebar_progress(completed: int) -> None:
    """Render a lightweight stage tracker in the sidebar."""
    stages = [
        "1. Profile input",
        "2. Risk + explanation",
        "3. Asset allocation",
        "4. Recommendations",
        "5. Discuss & approve",
    ]
    with st.sidebar:
        st.subheader("Pipeline progress")
        for i, label in enumerate(stages, start=1):
            done = i <= completed
            icon = "x" if done else "o"
            st.markdown(f"{icon} **{label}**" if done else f"{icon} {label}")
        st.caption("Stage 6 (execution) appears after explicit approval.")
        # Live MegaBull connection badge
        status = stage6_status()
        st.markdown(f"MegaBull: **{status}**")


def _feature_vector(fd: Dict[str, Any]) -> pd.DataFrame:
    """Single choke point from Stage 1 to Stage 2 (encodes + validates)."""
    return stage1_input.buildUserProfile(fd)


def _reset_approval_state() -> None:
    """Require fresh approval whenever the profile or proposed portfolio changes."""
    for key in (
        "approval_choice",
        "approved",
        "approved_recs",
        "investable_amount",
        "execution_result",
        "execution_result_signature",
    ):
        st.session_state.pop(key, None)


def _render_risk_and_allocation(
    fv: pd.DataFrame,
    form_data: Optional[Dict[str, Any]] = None,
    research_snapshot: Optional[Dict[str, Any]] = None,
):
    """Stages 2 + 3 on one screen, side by side, personalized to user input and research."""
    risk = stage2_risk.classifyRisk(fv)
    explanation = stage2_risk.explainRisk(fv)
    allocation = stage3_allocation.allocateAssets(
        risk,
        user_profile=form_data,
        research_data=research_snapshot,
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Risk classification & explanation (Stage 2)")
        st.metric("Predicted risk category", explanation["predicted_category"])
        probs = pd.DataFrame(
            [{"category": k, "probability": v} for k, v in explanation["class_probabilities"].items()]
        )
        st.bar_chart(probs.set_index("category"))
        st.caption(explanation["text_summary"])
        with st.expander("Per-feature SHAP contributions (waterfall-ready)"):
            contrib = pd.DataFrame(explanation["contributions"])
            st.dataframe(contrib, hide_index=True, width="stretch")
            c = contrib.set_index("feature")["contribution"]
            st.bar_chart(c)
        st.caption("SHAP values are exact tree-path attributions for the predicted class; "
                   "they sum to the model output minus the base rate (waterfall-ready).")
    with right:
        st.subheader("Suggested asset allocation (Stage 3)")
        st.dataframe(pd.DataFrame(
            [{"asset_class": k, "weight_pct": v} for k, v in allocation.items()]
        ), hide_index=True, width="stretch")
        st.caption(stage3_allocation.explain_allocation(
            allocation,
            risk,
            user_profile=form_data,
            research_data=research_snapshot,
        ))
    return risk, explanation, allocation


def _render_recommendations(recs: List[stage4_recommendation.Recommendation]) -> List[stage4_recommendation.Recommendation]:
    st.subheader("Recommended instruments (Stage 4)")
    if not recs:
        st.warning("No instruments matched your risk profile in the mock universe.")
        return []
    rows = []
    for r in recs:
        rows.append({
            "name": f"{r.name} ({r.ticker})",
            "type": r.kind,
            "bucket": r.bucket,
            "weight_pct": round(r.target_weight_pct, 1),
            "score": round(r.score, 1),
            "why": r.explanation,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    return recs


def _render_research_cards(recs: List[stage4_recommendation.Recommendation]) -> None:
    """Show the evidence, score components, risks, and observed price history."""
    import plotly.graph_objects as go

    st.subheader("Research evidence and scoring")
    for rec in recs:
        with st.expander(f"{rec.name} ({rec.ticker}) — score {rec.score:.1f}/100"):
            st.caption(rec.data_freshness)
            st.write(rec.explanation)
            score_rows = [
                {"Signal": key.replace("_", " ").title(), "Score (0-100)": value}
                for key, value in rec.score_breakdown.items()
            ]
            st.dataframe(pd.DataFrame(score_rows), hide_index=True, width="stretch")

            attributes = rec.attributes
            metrics = attributes.get("fundamental_metrics", {})
            st.write({
                "Observed price (INR)": attributes.get("price_inr"),
                "3-month price change (%)": attributes.get("momentum_3m_pct"),
                "Annualized historical volatility (%)": attributes.get("volatility_annualized_pct"),
                "Drawdown from observed 1-year high (%)": attributes.get("drawdown_from_1y_high_pct"),
                "Provider-reported P/E": metrics.get("trailingPE"),
                "Provider-reported revenue growth": metrics.get("revenueGrowth"),
                "Provider-reported earnings growth": metrics.get("earningsGrowth"),
                "News analysis method": attributes.get("sentiment_method"),
                "News sentiment (-1 to 1)": attributes.get("sentiment"),
            })
            statements = attributes.get("latest_financial_statement", {})
            if statements:
                st.markdown("**Latest available quarterly statements (provider-reported)**")
                for statement_name, values in statements.items():
                    st.caption(f"{statement_name.replace('_', ' ').title()} — {values.get('period', 'period unavailable')}")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Metric": key, "Reported value": value}
                                for key, value in values.items()
                                if key != "period"
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )
            if rec.strengths:
                st.markdown("**Strengths**")
                for item in rec.strengths:
                    st.write(f"- {item}")
            if rec.risks:
                st.markdown("**Risks and data limitations**")
                for item in rec.risks:
                    st.write(f"- {item}")

            history = attributes.get("price_history", [])
            if history:
                figure = go.Figure()
                figure.add_trace(go.Scatter(
                    x=[item["date"] for item in history],
                    y=[item["close"] for item in history],
                    mode="lines",
                    name=f"{rec.ticker} daily close",
                ))
                figure.update_layout(
                    title=f"{rec.ticker}: daily historical close (INR)",
                    xaxis_title="Date",
                    yaxis_title="INR",
                    height=320,
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    key=f"price_history_{rec.ticker}",
                )

            if rec.latest_news:
                st.markdown("**Recent news (GDELT-indexed; headline sentiment is approximate)**")
                for index, article in enumerate(rec.latest_news):
                    published = article.get("indexed_at") or "GDELT indexing date unavailable"
                    st.write(f"{published} — {article.get('title', '')}")
                    if article.get("url"):
                        st.link_button(
                            f"Open source {index + 1}",
                            article["url"],
                            key=f"news_{rec.ticker}_{index}",
                        )
            else:
                st.info("No matching recent news was found; this is not treated as a neutral signal.")

            st.markdown("**Supporting sources**")
            for index, source in enumerate(rec.sources):
                source_date = source.get("indexed_at") or source.get("retrieved_at") or ""
                st.write(f"{source.get('name', 'Source')} {source_date}".strip())
                if source.get("url"):
                    st.link_button(
                        f"Open research source {index + 1}",
                        source["url"],
                        key=f"source_{rec.ticker}_{index}",
                    )


def main() -> None:
    try:
        database.initialize_database()
    except (RuntimeError, SQLAlchemyError) as exc:
        st.error(
            f"Database initialization failed ({type(exc).__name__}). "
            f"{database.initialization_help(exc)}"
        )
        st.stop()

    user_id = auth.require_user()
    auth.render_account_sidebar()
    render_advisor(user_id)


def render_advisor(user_id: int) -> None:
    """Render the saved profile and recommendation flow for an authenticated account."""
    if "profile" not in st.session_state:
        st.session_state["profile"] = database.load_profile(user_id)
        st.session_state["assessment"] = database.load_assessment(user_id)
    if st.session_state.get("assessment"):
        with st.expander("Your last saved assessment"):
            st.json(st.session_state["assessment"])

    st.header("Step 1 - Your profile")
    submitted_profile = stage1_input.render_stage1_form(
        initial_data=st.session_state.get("profile"),
        user_id=user_id,
    )
    form_data = submitted_profile
    _sidebar_progress(0)
    if form_data is None:
        form_data = st.session_state.get("profile")
        if form_data is None:
            st.stop()
    else:
        st.session_state["profile"] = form_data

    try:
        fv = _feature_vector(form_data)
    except ValueError as exc:
        for err in str(exc).split("; "):
            st.error(err)
        st.stop()

    if submitted_profile is not None:
        st.session_state["assessment"] = None
        # When profile resubmitted, refresh recs
        st.session_state.pop("recs", None)
        _reset_approval_state()
        database.save_profile(user_id, submitted_profile)

    import research_data

    if st.button("Refresh online research", key="refresh_online_research"):
        research_data.clear_research_cache()
        st.session_state.pop("recs", None)
        st.session_state.pop("research_snapshot", None)
        st.rerun()
    if "research_snapshot" not in st.session_state:
        instruments = stage4_recommendation.load_instruments()
        st.session_state["research_snapshot"] = research_data.build_research_snapshot(instruments)
    research_snapshot = st.session_state["research_snapshot"]

    st.success("Feature vector built. Running Stages 2 and 3...")
    _sidebar_progress(1)
    risk, explanation, allocation = _render_risk_and_allocation(
        fv,
        form_data=form_data,
        research_snapshot=research_snapshot,
    )
    _sidebar_progress(3)

    # Initialize or fetch recommended instruments tailored to user profile & research
    profile_key = (
        risk,
        form_data.get("income"),
        form_data.get("savings"),
        form_data.get("age"),
        form_data.get("investment_horizon_years"),
        form_data.get("risk_appetite"),
        tuple(sorted(form_data.get("goals", []))),
    )
    if "recs" not in st.session_state or st.session_state.get("_recs_profile_key") != profile_key:
        recs = stage4_recommendation.buildRecommendations(
            risk,
            allocation,
            user_profile=form_data,
            research_data=research_snapshot,
        )
        st.session_state["recs"] = recs
        st.session_state["_recs_profile_key"] = profile_key
    else:
        recs = st.session_state["recs"]
        research_snapshot = st.session_state.get("research_snapshot", {})

    recs = _render_recommendations(recs)
    with st.expander("Free-source coverage and freshness"):
        st.write(f"Research snapshot retrieved: {research_snapshot.get('generated_at', 'unknown')}")
        st.write("Provider status:", research_snapshot.get("provider_status", {}))
        st.write("Available recommendation coverage:", research_snapshot.get("recommendation_coverage", {}))
        st.markdown("**Coverage notes**")
        for note in research_snapshot.get("coverage_notes", []):
            st.write(f"- {note}")
        amfi = research_snapshot.get("amfi", {})
        if amfi.get("status") == "ok":
            navs = amfi.get("navs", [])
            st.caption(
                f"AMFI NAV snapshot: {len(navs):,} records; latest date "
                f"{max((item['nav_date'] for item in navs), default='unknown')}."
            )
            fund_query = st.text_input(
                "Search current AMFI NAV records",
                key="amfi_nav_search",
                help="NAV only; these results are not ranked or investment recommendations.",
            ).strip().lower()
            if fund_query:
                matching_navs = [
                    item for item in navs if fund_query in item["name"].lower()
                ][:25]
                if matching_navs:
                    st.dataframe(
                        pd.DataFrame(matching_navs),
                        hide_index=True,
                        width="stretch",
                    )
                else:
                    st.info("No AMFI scheme name matched that search.")
        for source in research_snapshot.get("sources", []):
            if source.get("url"):
                st.link_button(
                    f"Open {source.get('name', 'research source')}",
                    source["url"],
                    key=f"coverage_source_{source.get('name', 'source').replace(' ', '_')}",
                )

    if not recs:
        st.warning(
            "No stocks were recommended because current prices, recent history, or "
            "company fundamentals did not meet the freshness and coverage checks. "
            "No mock values were substituted."
        )
        coverage = research_snapshot.get("recommendation_coverage", {})
        if coverage.get("rejected_stocks"):
            st.write("Research exclusions:")
            for item in coverage["rejected_stocks"]:
                st.write(f"- {item}")
        st.stop()
    _render_research_cards(recs)

    # Callback for chat or UI to update recommendations and persist assessment
    def _on_portfolio_change(updated_recs: List[stage4_recommendation.Recommendation]) -> None:
        _reset_approval_state()
        st.session_state["recs"] = updated_recs
        new_assessment = {
            "risk_category": risk,
            "risk_explanation": explanation["text_summary"],
            "allocation": allocation,
            "recommendations": [
                {
                    "ticker": r.ticker,
                    "name": r.name,
                    "kind": r.kind,
                    "bucket": r.bucket,
                    "weight_pct": r.target_weight_pct,
                    "score": r.score,
                    "explanation": r.explanation,
                    "score_breakdown": r.score_breakdown,
                    "strengths": r.strengths,
                    "risks": r.risks,
                    "latest_news": r.latest_news,
                    "sources": r.sources,
                    "data_freshness": r.data_freshness,
                }
                for r in updated_recs
            ],
        }
        database.save_assessment(user_id, new_assessment)
        st.session_state["assessment"] = new_assessment

    # Persist base assessment if not already saved
    if not st.session_state.get("assessment"):
        _on_portfolio_change(recs)

    _sidebar_progress(4)

    # Optional UI control to customize portfolio directly
    with st.expander("Customize portfolio (Add / Remove stock)"):
        all_instruments = stage4_recommendation.load_instruments()
        avail_stock_options = [
            f"{inst['name']} ({inst['ticker']})"
            for inst in all_instruments
            if inst.get("kind") == "stock"
        ]
        c_add1, c_add2 = st.columns([3, 1])
        with c_add1:
            chosen_stock = st.selectbox("Choose a stock to add", avail_stock_options, key="choose_stock_dropdown")
        with c_add2:
            if st.button("Add to portfolio", key="btn_add_stock_ui"):
                ticker_to_add = chosen_stock.split("(")[-1].replace(")", "").strip()
                ok, msg = stage5_discussion.add_stock_to_portfolio(
                    ticker_to_add,
                    {
                        "recommendations": recs,
                        "risk_category": risk,
                        "allocation": allocation,
                        "user_profile": form_data,
                        "research_snapshot": research_snapshot,
                        "on_portfolio_change": _on_portfolio_change,
                    }
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.info(msg)

    with st.expander("Recent economic, policy, and market headlines"):
        macro_articles = research_snapshot.get("macro_news", [])
        if not macro_articles:
            st.info("No current macro headlines were returned by the free news source.")
        for index, article in enumerate(macro_articles[:15]):
            st.write(
                f"{article.get('indexed_at') or 'GDELT indexing date unavailable'} — "
                f"{article.get('title', '')}"
            )
            st.link_button(
                f"Open macro source {index + 1}",
                article["url"],
                key=f"macro_news_{index}",
            )

    st.header("Step 2 - Discuss and approve (Stage 5)")
    st.markdown(stage5_discussion.presentRecommendation(recs))

    # --- conversational layer ------------------------------------------------
    chat_context = {
        "risk_category": risk,
        "allocation": allocation,
        "recommendations": recs,
        "risk_explanation": explanation.get("text_summary", ""),
        "user_profile": form_data,
        "research_snapshot": research_snapshot,
        "on_portfolio_change": _on_portfolio_change,
    }
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Review the plan above; ask me anything about the picks, risk, buy/sell execution, or view functions. You can even ask me to **'Add TCS'** or **'Remove DLF'**!"}
        ]
    st.caption(f"Discussion assistant: {stage5_discussion.chat_provider_label()}")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # Quick prompt actions
    prompt_from_quick = None
    with st.expander("💡 Suggested questions & quick actions", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button("💡 Why these picks?", key="q_why"):
                prompt_from_quick = "Why did you pick these instruments?"
            if st.button("🛡️ Stress test (-20% crash)", key="q_stress"):
                prompt_from_quick = "What if the market crashes by 20%?"
        with c2:
            if st.button("⚖️ Risk & weights", key="q_risk"):
                prompt_from_quick = "Explain my risk classification and portfolio weights"
            if st.button("🏢 Sector breakdown", key="q_sector"):
                prompt_from_quick = "What sectors am I invested in? Show sector breakdown"
        with c3:
            if st.button("📈 Portfolio metrics", key="q_metrics"):
                prompt_from_quick = "Show my portfolio metrics and weighted beta"
            if st.button("📊 Show my holdings", key="q_holdings"):
                prompt_from_quick = "Show my current holdings on MegaBull"
        with c4:
            if st.button("🛒 How BUY works", key="q_buy"):
                prompt_from_quick = "How does BUY execution work?"
            if st.button("🗑️ Clear chat", key="q_clear"):
                st.session_state.messages = [
                    {"role": "assistant", "content": "Chat reset. Ask me anything about the picks, risk, buy/sell execution, sector breakdown, stress tests, or view functions."}
                ]
                st.rerun()

    chat_input_val = st.chat_input("Ask about recommendations, buy/sell, view, stress test, or add a stock...")
    prompt = prompt_from_quick or chat_input_val
    if prompt:
        chat_context["conversation_history"] = list(st.session_state.messages[-6:])
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        answer = stage5_discussion.discussRecommendation(prompt, chat_context)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        if prompt_from_quick:
            st.rerun()

    # -------------------------------------------------------------------------
    # STAGE 6 INTEGRATION - APPROVAL & EXECUTION
    # -------------------------------------------------------------------------
    approved = stage5_discussion.requestPermission()
    _sidebar_progress(5)
    if approved:
        st.session_state.approved = True
        approved_recs_dict: List[Dict[str, Any]] = []
        for recc in recs:
            approved_recs_dict.append({
                "ticker": recc.ticker,
                "name": recc.name,
                "kind": recc.kind,
                "quantity": 0,  # Stage 6 derives quantity from allocation and price
                "order_type": "MKT",
                "duration": "CNC",
                "price": 0.0,
                "weight_pct": recc.target_weight_pct,
            })
        investable_amount = float(form_data.get("savings", 0.0))
        st.session_state.investable_amount = investable_amount
        st.session_state.approved_recs = approved_recs_dict

        import stage6_execution

        env_dry = os.getenv("INVESTXPLAIN_DRY_RUN", "0").strip().lower() in ("1", "true", "yes")
        paper_mode = st.sidebar.checkbox(
            "Enable MegaBull paper orders",
            value=not env_dry,
            help="MegaBull is the simulated paper-trading integration. Uncheck to preview only.",
        )
        dry_run = (not paper_mode) or env_dry
        execution_signature = (
            user_id,
            investable_amount,
            tuple(
                (item["ticker"], round(item["weight_pct"], 4))
                for item in approved_recs_dict
            ),
            dry_run,
        )
        if st.session_state.get("execution_result_signature") == execution_signature:
            result = st.session_state["execution_result"]
            if result["status"] in ("executed", "partial"):
                st.success(f"Execution returned: {result['status'].upper()}")
            elif result["status"] == "dry_run":
                st.info("Dry-run preview - no orders were placed.")
            else:
                st.warning(f"Execution failed: {result.get('message')}")
            st.json(result)
        else:
            st.warning("Approval alone does not submit orders.")
            if st.button(
                "Execute this approved portfolio on MegaBull",
                type="primary",
                key="execute_approved_portfolio",
            ):
                result = stage6_execution.executeInvestment(
                    approved_recs_dict,
                    investable_amount,
                    dry_run=dry_run,
                )
                st.session_state.execution_result = result
                if result["orders"] or result["status"] == "dry_run":
                    st.session_state.execution_result_signature = execution_signature
                if result["status"] in ("executed", "partial"):
                    st.success(f"Execution returned: {result['status'].upper()}")
                elif result["status"] == "dry_run":
                    st.info("Dry-run preview - no orders were placed.")
                else:
                    st.warning(f"Execution failed: {result.get('message')}")
                st.json(result)

        # ----- BUY / SELL Trade Operations -----------------------------------
        st.header("Trade management (Stage 6)")
        tab_buy, tab_sell = st.tabs(["Custom BUY Order", "SELL Order"])

        with tab_buy:
            st.caption("Place a custom BUY order for any instrument.")
            with st.form("custom_buy_form"):
                buy_col1, buy_col2 = st.columns(2)
                buy_ticker = buy_col1.text_input("Ticker to buy (e.g. RELIANCE, TCS)", key="custom_buy_ticker")
                buy_qty = buy_col2.number_input("Quantity", min_value=1, value=1, step=1, key="custom_buy_qty")
                buy_submitted = st.form_submit_button("Place BUY order", type="primary")
            if buy_submitted and buy_ticker.strip():
                buy_res = stage6_execution.executeCustomOrder(
                    ticker=buy_ticker.strip().upper(),
                    qty=int(buy_qty),
                    side="BUY",
                    dry_run=dry_run,
                )
                st.session_state["custom_buy_result"] = buy_res
                if buy_res["status"] in ("executed", "partial"):
                    st.success(f"BUY order placed: {buy_res.get('message')}")
                elif buy_res["status"] == "dry_run":
                    st.info(f"BUY dry-run preview: {buy_res.get('message')}")
                else:
                    st.warning(f"BUY failed: {buy_res.get('message')}")
                st.json(buy_res)

        with tab_sell:
            st.caption("Place a SELL order on existing holdings or stocks.")
            with st.form("custom_sell_form"):
                sell_col1, sell_col2 = st.columns(2)
                sell_ticker = sell_col1.text_input("Ticker to sell (e.g. RELIANCE, TCS)", key="sell_ticker_input")
                sell_qty = sell_col2.number_input("Quantity to sell", min_value=1, value=1, step=1, key="sell_qty_input")
                sell_submitted = st.form_submit_button("Place SELL order", type="secondary")
            if sell_submitted and sell_ticker.strip():
                sell_req = [{
                    "ticker": sell_ticker.strip().upper(),
                    "quantity": int(sell_qty),
                    "order_type": "MKT",
                    "duration": "CNC",
                }]
                sell_result = stage6_execution.executeSellOrders(sell_req, dry_run=dry_run)
                st.session_state["sell_result"] = sell_result
                if sell_result["status"] in ("executed", "partial"):
                    st.success(f"SELL returned: {sell_result['status'].upper()}")
                elif sell_result["status"] == "dry_run":
                    st.info("SELL dry-run preview - no real orders were placed.")
                else:
                    st.warning(f"SELL failed: {sell_result.get('message')}")
                st.json(sell_result)

            st.divider()
            st.markdown("#### Liquidate entire portfolio")
            st.caption("Sell all active delivery stock holdings at market reference prices.")
            if st.button("🚨 Sell all stock holdings", key="btn_sell_all_stocks", type="primary"):
                try:
                    import megabull_agent.tools as mb_tools
                    plan = mb_tools.preview_sell_all_stock_holdings()
                    if not plan:
                        st.info("No active stock holdings found to liquidate.")
                    else:
                        sell_all_res = mb_tools.execute_sell_all_stock_holdings(plan)
                        if sell_all_res.get("status") in ("submitted", "partial"):
                            st.success(f"Successfully placed liquidation orders for {len(plan)} holding(s)!")
                        else:
                            st.warning(f"Liquidation result: {sell_all_res.get('status')}")
                        st.json(sell_all_res)
                except Exception as exc:
                    st.error(f"Error selling all holdings: {exc}")

        # ----- VIEW orders / positions / holdings ----------------------------
        st.header("Portfolio view (Stage 6)")
        st.caption("Inspect live MegaBull simulator orders, positions, and holdings.")
        view_col1, view_col2, view_col3 = st.columns(3)
        with view_col1:
            if st.button("View orders", key="view_orders_btn"):
                orders_result = stage6_execution.viewOrders()
                st.session_state.view_orders = orders_result
            if "view_orders" in st.session_state:
                st.subheader("Orders")
                st.json(st.session_state.view_orders)
        with view_col2:
            if st.button("View positions", key="view_positions_btn"):
                positions_result = stage6_execution.viewPositions()
                st.session_state.view_positions = positions_result
            if "view_positions" in st.session_state:
                st.subheader("Positions")
                st.json(st.session_state.view_positions)
        with view_col3:
            if st.button("View holdings", key="view_holdings_btn"):
                holdings_result = stage6_execution.viewHoldings()
                st.session_state.view_holdings = holdings_result
            if "view_holdings" in st.session_state:
                st.subheader("Holdings")
                st.json(st.session_state.view_holdings)
    else:
        st.session_state.approved = False


if __name__ == "__main__":
    main()
