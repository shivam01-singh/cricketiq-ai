# CRICKETIQ AI — The Intelligence Behind Cricket
*Predict the Game. Decode the Performance. Understand the Player.*

A complete cricket machine-learning platform: **match-outcome prediction, player performance prediction,
player ranking & impact scoring, K-Means role clustering, and an explainable insights engine**, wrapped in a dark
futuristic Streamlit dashboard. Every metric shown is computed from real hold-out predictions — nothing is hard-coded.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py            # optional: trains + saves models in ~15 s (the app also does this automatically)
streamlit run app.py       # opens http://localhost:8501
python -m pytest -q        # 10 automated tests (leakage, metrics, predictions, clustering)
```

## Data: real vs demo mode
| Mode | When | What |
|---|---|---|
| **REAL** | `data/raw/matches.csv` **and** `data/raw/deliveries.csv` exist | Real IPL history |
| **DEMO** | files absent | A *synthetic* ball-by-ball simulation (fictional teams "Alpha Strikers"… and players "ALP Player 01"…). Badge + warning banner appear on every page. It is never presented as real data. |

**Real data is included:** IPL 2008-2026 (1,243 matches) in `data/raw/`, derived from [Cricsheet](https://cricsheet.org) (ODC Attribution License).
Refresh it with `python -m src.prepare_data && python train.py`. No-result matches (9) are excluded from training and player totals.

**Using your own data instead:**
1. Download the *"IPL Complete Dataset (2008–2024)"* from Kaggle (or convert Cricsheet's IPL JSON/CSV) — you need
   `matches.csv` and `deliveries.csv`.
2. Put both files in `data/raw/`.
3. Run `python train.py` (the app also retrains automatically if it finds real data while holding demo models).

The loader understands both column layouts (`batsman`/`batter`, with or without `extras_type`), renames
franchises (Delhi Daredevils→Delhi Capitals, Kings XI Punjab→Punjab Kings, …), drops no-result matches and
normalises over numbering. *Note: the loader was verified against the Kaggle column layout with converted test data;
run it once on your actual download and check the Pipeline tab before presenting.*

## Project structure
```
app.py                      Home dashboard (KPIs, model panel, insights, history)
pages/1_Match_Predictor.py  Teams/venue/toss -> probabilities, confidence, factor explanation, insights
pages/2_Player_Analytics.py Performance prediction · rankings · K-Means clusters · timeline
pages/3_Player_Comparison.py Radar + table comparison of 2-4 players
pages/4_Model_Insights.py   Metrics, confusion matrices, ROC, importances, elbow/silhouette, retrain
src/data_loader.py          real-data loader + labelled synthetic demo generator
src/feature_engineering.py  MatchState (Elo/form/H2H/venue), player tables, leakage-free history features
src/match_prediction.py     LR / Random Forest / Gradient Boosting / (XGBoost) comparison + explainable predict
src/player_prediction.py    runs, strike rate, wickets, economy regressors + performance-band classifier
src/player_clustering.py    career stats, impact ranking, consistency, K-Means + elbow + silhouette + PCA
src/insights_engine.py      sentences generated from computed numbers
src/model_evaluation.py     accuracy/precision/recall/F1/ROC-AUC/confusion, MAE/RMSE/R²
src/pipeline.py, train.py   orchestration; saves models/*.joblib and models/metrics_summary.json
tests/                      pytest suite      docs/PRESENTATION.md   viva + presentation pack
```

## ML pipeline (what the code does)
1. Load → 2. explore → 3. clean → 4. feature engineering → 5. encode/scale → 6. **chronological** 70/15/15 split →
7. train several models → 8. select on **validation** → 9. report on untouched **test** → 10. refit on all history and save with joblib.

**Leakage prevention.** Match features come from a running `MatchState` that is updated *after* each match is featurised
(a unit test proves changing a match's result does not change its own features). Player features are
shifted expanding/rolling means. The test set is the latest 15 % of matches and never influences model choice.

## Deploying online
* **Streamlit Community Cloud (easiest, free):** push this folder to GitHub → share.streamlit.io → *New app* →
  pick the repo, main file `app.py`. For real data, commit `data/raw/*.csv` (remove them from `.gitignore`) or commit the
  trained `models/*.joblib`. First load trains in ~15 s if no models exist.
* **Hugging Face Spaces:** create a *Streamlit* Space, upload the folder.
* **Docker / any VM:** `docker build -t cricketiq . && docker run -p 8501:8501 cricketiq`.

## Honest notes (read before the viva)
* Cricket outcomes are high-variance: expect match accuracy well below 70 % on real data; single-innings player
  prediction has modest R². The app shows a *baseline* beside every model so you can say exactly how much ML adds.
* The held-out test set can be small (≈50 matches in demo mode) — accuracy is noisy; ROC-AUC/log-loss are steadier.
* Predictions use only team/player history; no squad, pitch, weather or live-form data.
* The all-rounder label is a rule-based overlay (≥150 balls faced and ≥180 balls bowled), not a K-Means cluster.
