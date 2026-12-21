import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import ui, viz
from src.config import MODELS

ui.setup("Model Insights", "🧠")
art = ui.get_artifacts()
ui.sidebar_status(art)
mb, pl, intel, src = art["match"], art["player"], art["intel"], art["tables"]["source"]

st.title("🧠 Model Insights & Evaluation")
st.caption("Every number on this page was computed during training on held-out, later-in-time data.")
ui.demo_banner(art)

t1, t2, t3, t4 = st.tabs(["Match-outcome model", "Player models", "Clustering", "Pipeline & data"])

# ---------------------------------------------------------------- match model
with t1:
    sm = mb["selected_metrics"]
    k = st.columns(5)
    for col, (l, v, c) in zip(k, [("Accuracy", f"{sm['accuracy'] * 100:.1f}%", "g"), ("Precision", f"{sm['precision']:.3f}", "b"),
                                  ("Recall", f"{sm['recall']:.3f}", "g"), ("F1 score", f"{sm['f1']:.3f}", "b"),
                                  ("ROC-AUC", f"{sm['roc_auc']:.3f}", "g")]):
        col.markdown(ui.kpi(l, v, mb["name"], c), unsafe_allow_html=True)
    st.write("")
    sp = mb["split_dates"]
    st.markdown(f"**Chronological split** - train: {mb['n_train']} matches (to {sp['train_end']}) · validation: {mb['n_val']} "
                f"(to {sp['val_end']}) · test: {mb['n_test']} (to {sp['test_end']}). Model selected on **validation** AUC; "
                f"always-pick-majority baseline accuracy on test = **{mb['majority_baseline_acc'] * 100:.1f}%**.")
    comp = mb["comparison"]
    st.dataframe(comp.round(3), hide_index=True)
    a, b = st.columns(2)
    a.plotly_chart(viz.comparison_bar(comp, ["test_accuracy", "test_f1", "test_roc_auc"], "Model comparison (test set)"))
    b.plotly_chart(viz.roc_fig(mb["test_metrics"]))
    c, d = st.columns(2)
    c.plotly_chart(viz.confusion_fig(sm["confusion"], ["Team 2 wins", "Team 1 wins"]))
    d.plotly_chart(viz.importance_fig(mb["importance"]))
    if mb["n_test"] < 100:
        st.warning(f"The test set has only {mb['n_test']} matches, so accuracy is noisy (± ~{100 / (mb['n_test'] ** 0.5):.0f} points). "
                   "Use ROC-AUC and log-loss together, and prefer real multi-season data for the final demo.")
    with st.expander("Metric formulas"):
        st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}\quad Precision=\frac{TP}{TP+FP}\quad Recall=\frac{TP}{TP+FN}")
        st.latex(r"F1=\frac{2\cdot Precision\cdot Recall}{Precision+Recall}\quad AUC=P(\hat p_{win}>\hat p_{loss})")

# ---------------------------------------------------------------- player models
with t2:
    st.markdown("Each task compares trained models against a **baseline** (predicting the player's own career average). "
                "A model is only useful if it beats that baseline - the tables show honestly whether it does.")
    for key, title, metric in [("bat_runs", "Batting - expected runs", "test_rmse"), ("bat_sr", "Batting - expected strike rate", "test_rmse"),
                               ("bowl_wkts", "Bowling - expected wickets", "test_rmse"), ("bowl_econ", "Bowling - expected economy", "test_rmse")]:
        t = pl[key]["table"]
        base = t[t["model"].str.startswith("Baseline")][metric].iloc[0]
        sel = t[t["selected"]].iloc[0]
        delta = (base - sel[metric]) / base * 100
        st.markdown(f"##### {title}  -  selected: **{sel['model']}**  ·  RMSE vs baseline: **{delta:+.1f}%**")
        a, b = st.columns([1.2, 1])
        a.dataframe(t.round(3), hide_index=True)
        b.plotly_chart(viz.pred_vs_actual(pl[key]["test_actual"], pl[key]["test_pred"], "Predicted vs actual (test)"))
    st.markdown("##### Batting performance band (classification: Low <15 · Medium 15-34 · High 35+)")
    ct = pl["bat_cat"]
    a, b = st.columns([1.2, 1])
    a.dataframe(ct["table"].round(3), hide_index=True)
    b.plotly_chart(viz.confusion_fig(ct["confusion"], ["Low", "Medium", "High"], f"{ct['name']} - confusion"))
    st.info("Single-innings cricket is very noisy, so R² values are modest and a career-average baseline is hard to beat. "
            "Reporting this honestly is part of the methodology.")

# ---------------------------------------------------------------- clustering
with t3:
    a, b = st.columns(2)
    a.plotly_chart(viz.elbow_fig(intel["cluster_bat"]["diagnostics"], intel["cluster_bat"]["best_k"], "Batters - elbow & silhouette"))
    b.plotly_chart(viz.elbow_fig(intel["cluster_bowl"]["diagnostics"], intel["cluster_bowl"]["best_k"], "Bowlers - elbow & silhouette"))
    st.dataframe(pd.concat([intel["cluster_bat"]["summary"], intel["cluster_bowl"]["summary"]], ignore_index=True)
                 .fillna(""), hide_index=True)

# ---------------------------------------------------------------- pipeline
with t4:
    st.markdown(f"**Data source:** {src['label']}  \n**Matches:** {src['n_matches']} · **Deliveries:** {src['n_deliveries']:,} "
                f"· **Seasons:** {src['seasons'][0]}-{src['seasons'][1]}")
    st.markdown("""
**Pipeline:** load → explore → clean (drop no-result matches, normalise team names) → feature engineering → encode/scale →
chronological train / validation / test split → train several models → select on validation → report on test → save with joblib.

**Leakage controls:** match features come from a running state updated *after* each match; player features are shifted
expanding/rolling means that never include the current innings; the test set is the most recent 15 % of matches and is never
used for model selection. Opposition / venue / player identities are encoded as historical target means (leak-free
target encoding) instead of sparse one-hot vectors.
""")
    f = MODELS / "metrics_summary.json"
    if f.exists():
        st.download_button("Download metrics_summary.json", f.read_text(), file_name="metrics_summary.json")
    if st.button("Retrain all models now"):
        from src.pipeline import train_all
        with st.spinner("Training ..."):
            train_all(verbose=False)
        st.cache_resource.clear()
        st.rerun()
