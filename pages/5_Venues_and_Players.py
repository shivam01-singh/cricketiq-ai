import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import ui

ui.setup("Venues & Players", "🏟️")
art = ui.get_artifacts()
ui.sidebar_status(art)
t = art["tables"]
m, bat, bowl = t["matches"], t["bat"], t["bowl"]

st.title("🏟️ Venues & Players")
ui.demo_banner(art)
venues_tab, players_tab = st.tabs(["Venues", "All players"])

with venues_tab:
    first = bat[bat["inning"] == 1]
    # runs off the bat only (extras are not in the batting table)
    score = first.groupby(["venue", "match_id"])["runs"].sum().groupby("venue").mean()
    chased = m.merge(first[["match_id", "batting_team"]].drop_duplicates(), left_on="id", right_on="match_id")
    chased["chase_win"] = chased["winner"] != chased["batting_team"]
    g = chased.groupby("venue").agg(matches=("id", "size"), chase_win_pct=("chase_win", "mean"))
    g["chase_win_pct"] = (g["chase_win_pct"] * 100).round(1)
    g["avg_1st_innings_bat_runs"] = score.round(1)
    st.dataframe(g.sort_values("matches", ascending=False))

with players_tab:
    b = bat.groupby("batter").agg(matches_batted=("match_id", "nunique"), runs=("runs", "sum"),
                                  balls_faced=("balls", "sum"), fours=("fours", "sum"), sixes=("sixes", "sum"),
                                  highest=("runs", "max"))
    w = bowl.groupby("bowler").agg(matches_bowled=("match_id", "nunique"), wickets=("wkts", "sum"),
                                   balls_bowled=("balls", "sum"), runs_conceded=("runs", "sum"))
    p = b.join(w, how="outer").rename_axis("player").reset_index()
    p["strike_rate"] = (p["runs"] / p["balls_faced"] * 100).round(1)
    p["economy"] = (p["runs_conceded"] * 6 / p["balls_bowled"]).round(2)
    q = st.text_input("Search player (scorecard name, e.g. V Kohli, JJ Bumrah)")
    if q:
        p = p[p["player"].str.contains(q, case=False, regex=False)]
    st.caption(f"{len(p)} players")
    st.dataframe(p.sort_values("runs", ascending=False), hide_index=True)
