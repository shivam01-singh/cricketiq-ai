# CricketIQ AI — Presentation & Viva Pack

> Rule for every number you quote: read it from the **Model Insights** page of *your* run. Results depend on the dataset
> (real IPL vs demo) — never quote a figure you did not see on screen.

---
## 1. Project abstract
CricketIQ AI is an end-to-end machine-learning platform for cricket analytics. From ball-by-ball history it learns to
(1) predict match winners with calibrated probabilities and a factor-by-factor explanation, (2) estimate a player's expected
runs, strike rate, wickets and economy against a given opposition and venue, (3) rank players with a transparent impact score,
and (4) discover player roles with K-Means clustering. A rule-based insights engine turns the computed numbers into plain-English
observations. All models are evaluated on later-in-time data to avoid leakage.

## 2. Problem statement
Traditional cricket analysis relies on descriptive statistics (averages, strike rates) and expert intuition. These do not
quantify *win probability*, ignore context (opposition, venue, form), and cannot group players by playing style objectively.

## 3. Objectives
1. Predict the match winner and its probability from pre-match information only.
2. Predict player performance with context (opposition, venue, innings, recent form).
3. Rank and group players using transparent, reproducible methods.
4. Explain every prediction. 5. Evaluate honestly against baselines.

## 4. Proposed solution
A reproducible Python pipeline (pandas, scikit-learn, joblib) + Streamlit dashboard. Supervised learning (classification,
regression) for prediction; unsupervised learning (K-Means) for role discovery; statistical scoring for ranking.

## 5. System architecture
```
 CSV data (matches, deliveries)  ──►  data_loader  ──►  feature_engineering  ──►  models
  or synthetic DEMO generator          (clean/normalise)   (MatchState, history      │ match_prediction (LR/RF/GB/XGB)
                                                            features, career stats)  │ player_prediction (regress + classify)
                                                                                     │ player_clustering (rank + K-Means)
                                       joblib artefacts  ◄───────────────────────────┘
                                             │
              insights_engine  ◄─────────────┤────►  Streamlit pages (Home, Match, Player, Compare, Model Insights)
```

## 6. Data-flow diagram
```
User input (teams, venue, toss) ─► validate ─► MatchState.features() ─► classifier.predict_proba ─► P(win)
                                                         │                         │
                                                         └── occlusion explanation ┴─► insights_engine ─► UI + history log
Training:  history ─► for each match in time order: features(before) ─► store ─► state.update(result)
```

## 7. Algorithms used and why
| Task | Algorithm(s) | Why |
|---|---|---|
| Match winner | **Logistic Regression** (baseline), **Random Forest**, **Gradient Boosting**, XGBoost if installed | LR: interpretable, hard-to-overfit baseline on small data. RF: non-linear interactions, robust. GB/XGB: strongest tabular learners. Best chosen on validation ROC-AUC. |
| Runs / SR / wickets / economy | **Ridge**, **Random Forest**, **Hist. Gradient Boosting** (+XGB) vs **career-average baseline** | Continuous targets; baseline proves whether ML adds value. |
| Performance band (Low/Med/High) | **Logistic Regression**, **Random Forest** vs majority class | Multi-class view of the same innings outcome. |
| Player roles | **K-Means** + StandardScaler + Elbow + Silhouette + PCA (2-D plot) | Unsupervised; no labels exist for "role". |
| Ranking | z-score weighted **impact score** | Transparent, defensible weights (not a black box). |
| Explanation | **Occlusion** (replace one feature by its training mean) and **permutation importance** | Model-agnostic, works for LR/RF/GB/XGB. |

## 8. Dataset description
IPL ball-by-ball data: `matches.csv` (one row per match: teams, venue, toss, winner, date) and `deliveries.csv`
(one row per ball: batter, bowler, runs, wicket, extras, over). Demo mode uses a **synthetic** simulation with fictional teams.

## 9. Feature engineering
* **Match (6 features):** Elo difference (K=24, start 1500) · last-5 win-rate difference · head-to-head rate · venue win-rate
  difference · toss won by Team 1 · toss decision = bat. Rates are Laplace-smoothed, so tiny samples do not give extreme values.
* **Player:** per target (runs, SR, balls, position / wickets, economy, balls): prior career mean, last-5 mean, mean vs this opposition,
  mean at this venue, prior std, number of prior innings, innings number.
* **Encoding:** opposition/venue/player are encoded as *historical target means* (leak-free target encoding) instead of one-hot columns.
* **Scaling:** StandardScaler inside LR/Ridge pipelines and before K-Means; trees need none.
* **Missing values:** first-ever innings fall back to the expanding global mean (never future data).

## 10. Model training process
Sort chronologically → first 70 % train, next 15 % validation, last 15 % test → fit every candidate on train →
choose by validation (AUC for classification, RMSE for regression, macro-F1 for bands) → report test metrics →
refit chosen model on all history → save with joblib. Hyper-parameters are deliberately conservative (shallow trees,
minimum leaf size) because the data is small.

## 11. Evaluation metrics & formulas
Classification: Accuracy = (TP+TN)/(TP+TN+FP+FN) · Precision = TP/(TP+FP) · Recall = TP/(TP+FN) · F1 = 2PR/(P+R) ·
ROC-AUC = P(score of a random positive > score of a random negative) · Log-loss = −mean[y·log p + (1−y)·log(1−p)].
Regression: MAE = mean|y−ŷ| · RMSE = √mean(y−ŷ)² · R² = 1 − Σ(y−ŷ)²/Σ(y−ȳ)².
Clustering: Inertia = Σ‖x−μ_cluster‖² · Silhouette = (b−a)/max(a,b) (a = mean intra-cluster distance, b = nearest other cluster).

## 12. Results
Open **Model Insights** and read: the model-comparison table, selected model, test accuracy/F1/AUC, confusion matrix, ROC curves,
permutation importance, and the player-model tables with the **baseline row**. Also quote the chosen k and silhouette per clustering.
*Say honestly whether ML beat the baseline — it is a strength, not a weakness.*

## 13. Limitations
Only team/player history is used (no squads, pitch, weather, injuries, live state). Small test sets give noisy accuracy.
Single-innings scores are inherently noisy (low R²). Elo is a simple strength proxy. K-Means assumes roughly spherical clusters.
The all-rounder tag is rule-based. Demo data is synthetic and only validates the software, not cricket truths.

## 14. Future scope
Playing-XI aware features · live win-probability by over (ball-by-ball model) · pitch/weather features · SHAP explanations ·
hyper-parameter search with time-series cross-validation · calibration (isotonic/Platt) · DLS/format-specific models (T20/ODI/Test) ·
FastAPI + React service layer.

## 15. Conclusion
CricketIQ AI shows a full, leakage-aware ML lifecycle on a real problem: feature engineering from raw events, honest model
comparison against baselines, explainability, unsupervised discovery, and a deployable product.

---
## 16. Why this qualifies as a Machine Learning project
* Models **learn parameters from data** (coefficients, tree splits, cluster centroids) rather than following hand-written rules.
* Supervised learning (classification + regression), **unsupervised** learning (K-Means), proper train/validation/test discipline.
* Quantitative evaluation vs baselines; model selection by data; saved, reusable trained models; predictions on unseen inputs.
* Only the insight *sentences* and the impact-score weights are rule-based, and they are labelled as such.

## 17. Traditional analytics vs CricketIQ AI
| Aspect | Traditional | CricketIQ AI |
|---|---|---|
| Output | Averages, rankings | Win probabilities, expected runs/wickets, clusters |
| Context | Mostly ignored | Opposition, venue, form, toss, Elo |
| Evidence | Opinion + totals | Hold-out metrics vs baselines |
| Grouping | Manual (opener, finisher…) | Data-driven K-Means |
| Explanation | Narrative | Per-factor effect on probability |
| Adaptivity | Manual updates | Retrain on new data in seconds |

---
## 18. Five-minute presentation script
**0:00 – Hook (30 s).** "Cricket is full of statistics but few predictions. CricketIQ AI answers: who is likely to win, how will this player perform, and what *type* of player is he?" *(show Home)*
**0:30 – Data & pipeline (45 s).** "We use IPL ball-by-ball data. Everything is split by time — train on the past, test on the future — so the model never sees the answer. (Point at the DATA badge: real or demo.)" *(Model Insights → Pipeline tab)*
**1:15 – Match prediction (90 s).** *(Match Predictor)* Choose two teams, venue, toss → Run. "The gauge is the favourite's win probability; confidence shows how far from 50/50. The bar chart is the explanation: each factor's effect on the probability. The insights below are generated from these numbers." Switch the toss and re-run to show the probability change.
**2:45 – Player intelligence (75 s).** *(Player Analytics)* Predict a batter: "Left = ML predictions, right = plain statistics — we never mix them." Open Rankings (impact formula) and Clusters: "K-Means found these roles; elbow + silhouette justify k."
**4:00 – Honest evaluation (45 s).** *(Model Insights)* "Here are accuracy, F1, ROC-AUC and the confusion matrix on unseen matches, compared against a baseline. For players the improvement over the career average is small because single innings are noisy — we report that honestly."
**4:45 – Close (15 s).** "Real ML pipeline, explainable predictions, deployable app. Future work: live in-match win probability and playing-XI features. Thank you."

## 19. How to demonstrate each ML feature live
| Feature | Click path | Say |
|---|---|---|
| Match prediction | Match Predictor → pick teams → Run | probability, confidence, factor chart |
| Leakage control | Model Insights → Pipeline tab | chronological split dates |
| Model comparison | Model Insights → Match model | table + ROC + selected model |
| Player prediction | Player Analytics → Performance prediction | predicted vs calculated panels |
| Ranking | Player Analytics → Rankings | impact formula, high-impact filter |
| Clustering | Player Analytics → Role clusters | scatter, elbow/silhouette, meanings |
| Comparison | Player Comparison | radar percentiles |
| Insights engine | any prediction | sentences change with inputs |

---
## 20. Technical viva — 25 questions
1. **What is the problem and why ML?** Predict outcomes/performance from history; patterns across many matches are too complex for fixed rules.
2. **Is it supervised or unsupervised?** Both: classification/regression are supervised; K-Means is unsupervised.
3. **What is the target for match prediction?** Binary: 1 if Team 1 won.
4. **Why chronological split?** Real use predicts the future; random splitting leaks future information and inflates scores.
5. **What is data leakage and how did you prevent it?** Using information unavailable at prediction time. Features come from a state updated *after* each match; player stats use shifted means; test data never used for selection; a unit test checks it.
6. **What is Elo?** A rating updated after each match: R' = R + K(actual − expected), expected = 1/(1+10^((Rb−Ra)/400)).
7. **Why smooth win rates?** (w+1)/(g+2) avoids 0 %/100 % from tiny samples.
8. **Why a baseline model?** To measure how much more complex models add; LR is simple and interpretable.
9. **Why Random Forest?** Captures non-linear interactions, robust to noise, little tuning.
10. **Why did you select the model on validation, not test?** Selecting on test would leak; test stays an unbiased estimate.
11. **Why refit on all data at the end?** More history improves the deployed model; reported metrics still come from the untouched test split.
12. **How is the prediction explained?** Occlusion: replace one feature by its training average, measure the probability change.
13. **What does "confidence" mean here?** |p − 0.5|·2: Low <15 %, Moderate 15-35 %, High ≥35 %. It is margin, not calibrated certainty.
14. **How do you handle invalid input?** Validation raises errors (same team twice, toss winner not playing, unknown team) shown in the UI.
15. **How are categorical variables encoded?** Toss decision binary; teams/venues/players via leak-free historical statistics (target encoding).
16. **Why scale features?** LR/Ridge/K-Means are scale-sensitive; trees are not.
17. **What are rolling "last-5" features?** Mean of the previous five innings (shifted so the current innings is excluded) = recent form.
18. **What do you predict vs calculate for players?** Predicted: expected runs, SR, wickets, economy, performance band. Calculated: career average, strike rate, last-5, vs-opposition averages.
19. **How is the impact score defined?** 0.30·z(avg)+0.25·z(SR)+0.25·z(runs/inn)+0.20·z(consistency), scaled 0-100; bowlers analogous with economy and wicket rate.
20. **What is consistency?** 1/(1+CV) where CV = std/mean of innings scores.
21. **How do you choose k in K-Means?** Compute inertia (elbow) and silhouette for k=2…8; pick the best silhouette within 3-6.
22. **How are clusters named?** After clustering, centroids are inspected and rule-labelled (e.g., highest avg+SR+runs → Elite). The names are interpretation, the groups are from K-Means.
23. **Why can R² be low for players?** Single-innings scores have huge random variance (dismissal luck); predictions can only capture the stable part.
24. **How do you know the model isn't overfitting?** Train/val/test gap, shallow trees, minimum leaf sizes, comparison with baseline.
25. **How would you improve it?** Playing-XI features, live ball-by-ball model, SHAP, calibration, time-series CV, more seasons.

## 21. Ten questions on ML algorithms & evaluation
1. **Logistic regression: how does it output probability?** p = σ(w·x+b) = 1/(1+e^−(w·x+b)); fitted by minimising log-loss.
2. **Random Forest: why does bagging help?** Averaging many decorrelated trees (bootstrap rows + random feature subsets) reduces variance.
3. **Gradient boosting vs RF?** Boosting adds shallow trees sequentially, each correcting the previous residuals (reduces bias); RF averages independent trees (reduces variance).
4. **Accuracy vs ROC-AUC — which is more trustworthy here?** AUC: threshold-free and steadier on small test sets; accuracy depends on a 0.5 cut-off and sample size.
5. **Precision vs recall in this problem?** Precision = of predicted Team-1 wins, how many were right; recall = of actual Team-1 wins, how many found. F1 balances them.
6. **Read the confusion matrix.** Rows = actual, columns = predicted; diagonal = correct; off-diagonal = false positives/negatives.
7. **What is log-loss and why report it?** It penalises confident wrong probabilities; important because we output probabilities.
8. **MAE vs RMSE?** MAE = average absolute error (robust); RMSE squares errors so large misses weigh more.
9. **How does K-Means work?** Initialise k centroids → assign points to nearest → recompute centroids → repeat until stable; minimises inertia. Uses n_init=10 restarts.
10. **What does a silhouette score of 0.33 mean?** Moderately separated clusters (1 = perfect, 0 = overlapping, <0 = misassigned); real player data is a continuum, so moderate values are expected.
