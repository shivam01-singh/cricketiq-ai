import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import ui, viz
from src.insights_engine import batter_insights, bowler_insights
from src.player_clustering import player_role, player_timeline
from src.player_prediction import predict_batter, predict_bowler

ui.setup("Player Analytics", "📈")
art = ui.get_artifacts()
ui.sidebar_status(art)
intel, tables, models, mb = art["intel"], art["tables"], art["player"], art["match"]
cb, cw = intel["career_bat"], intel["career_bowl"]

st.title("📈 Player Analytics & Intelligence")
ui.demo_banner(art)
t1, t2, t3, t4 = st.tabs(["Performance prediction", "Rankings & impact", "Role clusters (K-Means)", "Performance timeline"])

# ------------------------------------------------------------------ 1. prediction
with t1:
    role = st.radio("Player type", ["Batter", "Bowler"], horizontal=True)
    c1, c2, c3, c4 = st.columns(4)
    pool = cb["batter"] if role == "Batter" else cw["bowler"]
    player = c1.selectbox("Player", list(pool))
    opp = c2.selectbox("Opposition", mb["teams"])
    venue = c3.selectbox("Venue", mb["venues"])
    inning = c4.selectbox("Innings", [1, 2])
    if st.button("Predict performance", type="primary"):
        try:
            if role == "Batter":
                pr = predict_batter(models, tables["bat"], player, opp, venue, inning)
                row = cb[cb["batter"] == player].iloc[0]
                ins = batter_insights(pr, player_role(intel, player), row)
                ui.add_history("Player", f"{player} vs {opp}", f"~{pr['exp_runs']:.0f} runs, SR {pr['exp_sr']:.0f}")
            else:
                pr = predict_bowler(models, tables["bowl"], player, opp, venue, inning)
                row = cw[cw["bowler"] == player].iloc[0]
                ins = bowler_insights(pr, player_role(intel, player), row)
                ui.add_history("Player", f"{player} vs {opp}", f"~{pr['exp_wkts']:.1f} wkts, econ {pr['exp_econ']:.1f}")
            st.session_state["player_result"] = (role, pr, ins)
        except ValueError as e:
            st.session_state.pop("player_result", None)
            st.error(str(e))
    saved = st.session_state.get("player_result")
    if saved:
        role_r, pr, ins = saved
        left, right = st.columns([1, 1])
        with left:
            st.markdown("##### 🤖 Predicted by ML model")
            if role_r == "Batter":
                m1, m2 = st.columns(2)
                m1.markdown(ui.kpi("Expected runs", f"{pr['exp_runs']:.0f}", pr["model_runs"]), unsafe_allow_html=True)
                m2.markdown(ui.kpi("Expected strike rate", f"{pr['exp_sr']:.0f}", pr["model_sr"], "b"), unsafe_allow_html=True)
                st.plotly_chart(viz.category_bars(pr["category_probs"]))
                st.caption(f"Performance band classifier: {pr['model_cat']}.")
            else:
                m1, m2 = st.columns(2)
                m1.markdown(ui.kpi("Expected wickets", f"{pr['exp_wkts']:.2f}", pr["model_wkts"]), unsafe_allow_html=True)
                m2.markdown(ui.kpi("Expected economy", f"{pr['exp_econ']:.2f}", pr["model_econ"], "b"), unsafe_allow_html=True)
        with right:
            st.markdown("##### 📊 Calculated from statistics (not predicted)")
            s = pr["stats"]
            if role_r == "Batter":
                rows = {"Innings played": s["innings"], "Career average": f"{s['career_avg']:.1f}",
                        "Career strike rate": f"{s['career_sr']:.1f}", "Runs / innings": f"{s['career_rpi']:.1f}",
                        "Last-5 innings avg": f"{s['last5_avg']:.1f}",
                        f"Avg vs {pr['opposition']} ({s['innings_vs_opp']} inns)": "-" if s["avg_vs_opp"] is None else f"{s['avg_vs_opp']:.1f}",
                        f"Avg at venue ({s['innings_at_venue']} inns)": "-" if s["avg_at_venue"] is None else f"{s['avg_at_venue']:.1f}"}
            else:
                rows = {"Innings bowled": s["innings"], "Wickets / innings": f"{s['career_wkts_per_inn']:.2f}",
                        "Career economy": f"{s['career_econ']:.2f}", "Last-5 wickets avg": f"{s['last5_wkts']:.2f}",
                        f"Wkts vs {pr['opposition']} ({s['innings_vs_opp']} inns)": "-" if s["wkts_vs_opp"] is None else f"{s['wkts_vs_opp']:.2f}",
                        f"Economy vs {pr['opposition']}": "-" if s["econ_vs_opp"] is None else f"{s['econ_vs_opp']:.2f}"}
            st.dataframe(pd.DataFrame({"Metric": list(rows), "Value": [str(v) for v in rows.values()]}), hide_index=True)
        st.subheader("AI player insights")
        st.markdown(ui.insights_html(ins, alt=True), unsafe_allow_html=True)

# ------------------------------------------------------------------ 2. rankings
with t2:
    which = st.radio("Rank", ["Batters", "Bowlers"], horizontal=True, key="rk")
    f1, f2 = st.columns(2)
    only_hi = f1.checkbox("High-impact only (top 10%)")
    only_cons = f2.checkbox("Consistent performers only") if which == "Batters" else False
    if which == "Batters":
        d = cb.copy()
        cols = ["rank", "batter", "impact_score", "avg", "sr", "runs_per_inn", "boundary_pct", "consistency",
                "high_impact", "consistent"]
        idc = "batter"
        st.caption("Impact score (0-100) = 0.30·z(average) + 0.25·z(strike rate) + 0.25·z(runs/innings) + 0.20·z(consistency). "
                   "Consistency = 1 / (1 + coefficient of variation of innings scores).")
    else:
        d = cw.copy()
        cols = ["rank", "bowler", "impact_score", "econ", "bowl_sr", "wkts_per_inn", "dot_pct", "high_impact"]
        idc = "bowler"
        st.caption("Impact score (0-100) = 0.35·z(wkts/inn) − 0.30·z(economy) − 0.20·z(balls/wkt) + 0.15·z(dot %).")
    if only_hi:
        d = d[d["high_impact"]]
    if only_cons:
        d = d[d["consistent"]]
    st.dataframe(d[cols].round(2), hide_index=True)
    top = d.head(15).sort_values("impact_score")
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=top["impact_score"], y=top[idc], orientation="h", marker_color=viz.GREEN))
    st.plotly_chart(viz.style(fig, 420, "Top 15 by impact score"))

# ------------------------------------------------------------------ 3. clusters
with t3:
    which = st.radio("Cluster", ["Batters", "Bowlers"], horizontal=True, key="cl")
    cl = intel["cluster_bat"] if which == "Batters" else intel["cluster_bowl"]
    hover = ["avg", "sr", "boundary_pct"] if which == "Batters" else ["econ", "bowl_sr", "wkts_per_inn"]
    st.caption(f"Features standardised (StandardScaler) → K-Means. k={cl['best_k']} chosen as the best silhouette "
               f"score in the range 3-6 (silhouette = {cl['silhouette']:.3f}). 2-D view = PCA "
               f"({sum(cl['explained_variance']) * 100:.0f}% of variance).")
    a, b = st.columns([1.4, 1])
    a.plotly_chart(viz.cluster_scatter(cl["players"], cl["id_col"], hover, f"{which}: K-Means clusters (PCA view)"))
    b.plotly_chart(viz.elbow_fig(cl["diagnostics"], cl["best_k"], "Elbow & silhouette"))
    st.dataframe(cl["summary"], hide_index=True)
    if intel["all_rounders"]:
        with st.expander(f"All-rounders (rule-based overlay): {len(intel['all_rounders'])} players"):
            st.write(", ".join(intel["all_rounders"]))

# ------------------------------------------------------------------ 4. timeline
with t4:
    p = st.selectbox("Batter", list(cb["batter"]), key="tl")
    tl = player_timeline(tables["bat"], p)
    st.plotly_chart(viz.timeline_fig(tl, p))
    by_season = tl.groupby("season").agg(innings=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"))
    by_season["strike_rate"] = (by_season["runs"] / by_season["balls"] * 100).round(1)
    st.dataframe(by_season.reset_index(), hide_index=True)
