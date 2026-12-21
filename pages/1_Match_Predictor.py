import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src import ui, viz
from src.insights_engine import match_insights
from src.match_prediction import predict_match

ui.setup("Match Predictor", "🎯")
art = ui.get_artifacts()
ui.sidebar_status(art)
b, phase = art["match"], art["tables"]["phase"]

st.title("🎯 Match Outcome Predictor")
st.caption(f"Model: **{b['name']}** (selected on validation data) - trained on {b['n_total']} chronological matches. "
           "Probabilities are P(Team 1 wins) from a classifier using only pre-match information.")
ui.demo_banner(art)

played = art["tables"]["matches"]
latest = played[played["season"] == played["season"].max()]
teams, venues = sorted(set(latest["team1"]) | set(latest["team2"])), b["venues"]   # current franchises only
c1, c2, c3 = st.columns(3)
team1 = c1.selectbox("Team 1", teams, index=0)
team2 = c2.selectbox("Team 2", teams, index=min(1, len(teams) - 1))
venue = c3.selectbox("Venue", venues)
c4, c5 = st.columns(2)
toss_winner = c4.radio("Toss won by", [team1, team2], horizontal=True)
decision = c5.radio("Toss decision", ["bat", "field"], horizontal=True)

if st.button("Run prediction", type="primary"):
    try:
        res = predict_match(b, team1, team2, venue, toss_winner, decision)
        st.session_state["match_result"] = res
        ui.add_history("Match", f"{team1} vs {team2} @ {venue}",
                       f"{res['favourite']} favoured ({max(res['p_team1'], res['p_team2']) * 100:.0f}%, "
                       f"{res['confidence']} confidence)")
    except ValueError as e:
        st.session_state.pop("match_result", None)
        st.error(str(e))

res = st.session_state.get("match_result")
if res:
    st.markdown(f"#### {res['team1']} vs {res['team2']} - {res['venue']}")
    g, r = st.columns([1, 1.25])
    with g:
        st.plotly_chart(viz.gauge(max(res["p_team1"], res["p_team2"]), f"{res['favourite']} win probability"))
        color = {"High": "g", "Moderate": "a", "Low": "r"}[res["confidence"]]
        st.markdown(f"Prediction confidence: <span class='chip {color}'>{res['confidence']}</span> "
                    f"<span style='color:#8CA0B5'>(margin from 50/50: {res['margin'] * 100:.0f}%)</span>",
                    unsafe_allow_html=True)
    with r:
        st.plotly_chart(viz.prob_bar(res["team1"], res["p_team1"], res["team2"], res["p_team2"]))
        st.plotly_chart(viz.contribution_chart(res["contributions"], res["team1"], res["team2"]))

    st.subheader("AI match insights")
    st.markdown(ui.insights_html(match_insights(res, b, phase)), unsafe_allow_html=True)
    st.subheader("Team phase strengths")
    st.plotly_chart(viz.phase_fig(phase, res["team1"], res["team2"]))
    with st.expander("How was this calculated?"):
        st.markdown(
            "1. Your inputs are turned into **six pre-match features** (Elo difference, last-5 form, head-to-head, "
            "venue record, toss winner, toss decision) from the team history *before* today.\n"
            f"2. The **{res['model_name']}** classifier outputs P(Team 1 wins).\n"
            "3. The factor chart re-runs the model six times, replacing one feature at a time with its training "
            "average; the change in probability is that feature's effect (works for any model).")
else:
    st.info("Choose two different teams, venue and toss scenario, then press **Run prediction**.")
