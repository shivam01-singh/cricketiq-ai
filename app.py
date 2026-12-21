"""CricketIQ AI - Home dashboard.   Run:  streamlit run app.py"""
import streamlit as st

from src import ui, viz
from src.insights_engine import dataset_insights

ui.setup("Home")
art = ui.get_artifacts()
ui.sidebar_status(art)

src, match, intel, tables = art["tables"]["source"], art["match"], art["intel"], art["tables"]
sm = match["selected_metrics"]

st.markdown("""
<div class='hero'>
  <h1>CRICKETIQ AI</h1>
  <p><b>The Intelligence Behind Cricket.</b> &nbsp;Predict the Game. Decode the Performance. Understand the Player.</p>
</div>""", unsafe_allow_html=True)
st.write("")
ui.demo_banner(art)

# ---- KPI strip
k = st.columns(6)
cards = [("Matches analysed", f"{src['n_matches']:,}", f"{src['seasons'][0]}-{src['seasons'][1]}", "g"),
         ("Ball-by-ball records", f"{src['n_deliveries']:,}", "deliveries", "b"),
         ("Teams", str(src["n_teams"]), "franchises / sides", "g"),
         ("Players profiled", f"{len(intel['career_bat']) + len(intel['career_bowl']):,}",
          "batting + bowling profiles", "b"),
         ("Match model accuracy", f"{sm['accuracy'] * 100:.1f}%", f"{match['name']} - hold-out", "g"),
         ("Match model ROC-AUC", f"{sm['roc_auc']:.3f}", f"{match['n_test']} unseen matches", "b")]
for col, c in zip(k, cards):
    col.markdown(ui.kpi(*c), unsafe_allow_html=True)
st.write("")

# ---- Row 1: modules + insights
left, right = st.columns([1.15, 1])
with left:
    st.subheader("Intelligence modules")
    a, b = st.columns(2)
    a.page_link("pages/1_Match_Predictor.py", label="🎯  Match Predictor", use_container_width=True)
    b.page_link("pages/2_Player_Analytics.py", label="📈  Player Analytics", use_container_width=True)
    a.page_link("pages/3_Player_Comparison.py", label="⚔️  Player Comparison", use_container_width=True)
    b.page_link("pages/4_Model_Insights.py", label="🧠  Model Insights", use_container_width=True)
    st.markdown("<div class='glass' style='margin-top:10px'><b>Model performance panel</b><br>"
                f"<span class='g'>Match outcome</span> - {match['name']}: accuracy "
                f"<b>{sm['accuracy'] * 100:.1f}%</b>, F1 <b>{sm['f1']:.3f}</b>, ROC-AUC <b>{sm['roc_auc']:.3f}</b> "
                f"(majority baseline {match['majority_baseline_acc'] * 100:.1f}%).<br>"
                f"<span class='b'>Player runs</span> - {art['player']['bat_runs']['name']}: MAE "
                f"<b>{art['player']['bat_runs']['table'].query('selected')['test_mae'].iloc[0]:.1f}</b> runs. &nbsp;"
                f"<span class='b'>Clustering</span> - batters k={intel['cluster_bat']['best_k']} "
                f"(silhouette {intel['cluster_bat']['silhouette']:.2f}), bowlers k={intel['cluster_bowl']['best_k']} "
                f"(silhouette {intel['cluster_bowl']['silhouette']:.2f}).</div>", unsafe_allow_html=True)
with right:
    st.subheader("Prediction insights")
    st.markdown(ui.insights_html(dataset_insights(art)), unsafe_allow_html=True)

# ---- Row 2: dataset charts
st.subheader("Dataset statistics")
c1, c2 = st.columns(2)
c1.plotly_chart(viz.matches_per_season(tables["matches"]))
c2.plotly_chart(viz.league_phase_fig(tables["phase"]))

# ---- Row 3: history
st.subheader("Recent analysis history")
h = ui.read_history()
if h.empty:
    st.info("No analyses yet - run a match or player prediction and it will be logged here.")
else:
    st.dataframe(h, hide_index=True)
