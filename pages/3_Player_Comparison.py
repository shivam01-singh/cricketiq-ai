import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import ui, viz

ui.setup("Player Comparison", "⚔️")
art = ui.get_artifacts()
ui.sidebar_status(art)
cb, cw = art["intel"]["career_bat"], art["intel"]["career_bowl"]

st.title("⚔️ Player Comparison Tool")
ui.demo_banner(art)
role = st.radio("Compare", ["Batters", "Bowlers"], horizontal=True)

if role == "Batters":
    df, idc = cb, "batter"
    metrics = {"avg": ("Average", True), "sr": ("Strike rate", True), "boundary_pct": ("Boundary %", True),
               "runs_per_inn": ("Runs / innings", True), "consistency": ("Consistency", True),
               "dot_pct": ("Dot-ball control", False)}
else:
    df, idc = cw, "bowler"
    metrics = {"econ": ("Economy", False), "bowl_sr": ("Wicket speed", False), "wkts_per_inn": ("Wickets / innings", True),
               "dot_pct": ("Dot-ball %", True)}

names = st.multiselect("Select 2-4 players", list(df[idc]), default=list(df[idc].head(2)), max_selections=4)
if len(names) < 2:
    st.info("Pick at least two players to compare.")
    st.stop()

# percentile of each player among all qualified peers (inverted where lower is better)
pct = {}
for col, (label, higher_better) in metrics.items():
    p = df[col].rank(pct=True) * 100
    pct[col] = p if higher_better else 100 - p + 100 / len(df)
series = {n: {metrics[c][0]: float(min(100, pct[c][df[idc] == n].iloc[0])) for c in metrics} for n in names}

a, b = st.columns([1.1, 1])
a.plotly_chart(viz.radar(series, "Percentile rank vs all qualified players (100 = best)"))
with b:
    show = df[df[idc].isin(names)].set_index(idc).loc[names]
    cols = ["impact_score"] + list(metrics) + ["innings"]
    st.dataframe(show[cols].round(2).T)
    wins = {n: 0 for n in names}
    for c, (label, hb) in metrics.items():
        best = show[c].idxmax() if hb else show[c].idxmin()
        wins[best] += 1
    leader = max(wins, key=wins.get)
    lead_text = (f"{leader} leads on {wins[leader]} of {len(metrics)} metrics and has the highest impact score "
                 f"({show.loc[leader, 'impact_score']:.0f}/100)." if show["impact_score"].idxmax() == leader else
                 f"{leader} leads on {wins[leader]} of {len(metrics)} metrics, while {show['impact_score'].idxmax()} "
                 f"has the highest overall impact score ({show['impact_score'].max():.0f}/100).")
    st.markdown(ui.insights_html([lead_text]), unsafe_allow_html=True)

if role == "Batters":
    st.subheader("Form over time")
    from src.player_clustering import player_timeline
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, n in enumerate(names):
        tl = player_timeline(art["tables"]["bat"], n)
        fig.add_scatter(x=tl["innings_no"], y=tl["rolling_runs"], mode="lines", name=n,
                        line=dict(color=viz.PALETTE[i % 6], width=3))
    fig.update_layout(xaxis_title="Innings number", yaxis_title="Rolling average runs (8 innings)")
    st.plotly_chart(viz.style(fig, 340))
