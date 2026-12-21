"""Match-outcome prediction: model comparison, chronological evaluation, explainable prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .feature_engineering import FEATURE_LABELS, MATCH_FEATURES, build_match_dataset
from .model_evaluation import binary_metrics, chrono_split

BASELINE_NAME = "Logistic Regression (baseline)"


def candidate_models() -> dict:
    c = {
        BASELINE_NAME: Pipeline([("scale", StandardScaler()),
                                 ("clf", LogisticRegression(C=0.5, max_iter=2000))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=15,
                                                random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=0.05,
                                                        subsample=0.8, random_state=SEED),
    }
    try:                                    # optional dependency
        from xgboost import XGBClassifier
        c["XGBoost"] = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     eval_metric="logloss", random_state=SEED, n_jobs=1)
    except Exception:
        pass
    return c


def train_match_model(matches: pd.DataFrame) -> dict:
    X, y, m, state = build_match_dataset(matches)
    n = len(X)
    if n < 60:
        raise ValueError(f"Need at least 60 completed matches to train, found {n}.")
    tr, va, te = chrono_split(n)
    Xtr, ytr, Xva, yva, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], X.iloc[te], y.iloc[te]

    rows, test_metrics, fitted = [], {}, {}
    for name, est in candidate_models().items():
        mdl = clone(est).fit(Xtr, ytr)                       # trained on TRAIN only
        pv = mdl.predict_proba(Xva)[:, 1]
        pt = mdl.predict_proba(Xte)[:, 1]
        mv, mt = binary_metrics(yva, pv), binary_metrics(yte, pt)
        test_metrics[name] = mt
        fitted[name] = mdl
        rows.append({"model": name, "val_auc": mv["roc_auc"], "val_log_loss": mv["log_loss"],
                     "test_accuracy": mt["accuracy"], "test_precision": mt["precision"],
                     "test_recall": mt["recall"], "test_f1": mt["f1"], "test_roc_auc": mt["roc_auc"],
                     "test_log_loss": mt["log_loss"]})
    comp = pd.DataFrame(rows)
    # selection uses the VALIDATION split only (test split stays untouched until reporting)
    best = comp.sort_values(["val_auc", "val_log_loss"], ascending=[False, True]).iloc[0]["model"]
    comp["selected"] = comp["model"].eq(best)

    perm = permutation_importance(fitted[best], Xva, yva, scoring="roc_auc", n_repeats=15,
                                  random_state=SEED)
    importance = pd.DataFrame({"feature": MATCH_FEATURES, "importance": perm.importances_mean,
                               "std": perm.importances_std}).sort_values("importance", ascending=False)

    final = clone(candidate_models()[best]).fit(X, y)        # deployment model: all history
    majority = float(max(yte.mean(), 1 - yte.mean()))
    return {
        "model": final, "name": best, "features": MATCH_FEATURES,
        "baseline_row": X.mean().to_dict(), "state": state,
        "teams": sorted(set(m["team1"]) | set(m["team2"])), "venues": sorted(m["venue"].unique()),
        "comparison": comp, "test_metrics": test_metrics, "selected_metrics": test_metrics[best],
        "importance": importance, "majority_baseline_acc": majority,
        "n_total": n, "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
        "split_dates": {"train_end": str(m["date"].iloc[tr.stop - 1].date()),
                        "val_end": str(m["date"].iloc[va.stop - 1].date()),
                        "test_end": str(m["date"].iloc[-1].date())},
        "team1_win_rate": float(y.mean()),
    }


def confidence_label(p: float) -> tuple[str, float]:
    margin = abs(p - 0.5) * 2
    return ("High" if margin >= 0.35 else "Moderate" if margin >= 0.15 else "Low"), margin


def predict_match(bundle: dict, team1: str, team2: str, venue: str, toss_winner: str,
                  toss_decision: str) -> dict:
    """Predict from user inputs. Raises ValueError for invalid input."""
    if not team1 or not team2:
        raise ValueError("Select both teams.")
    if team1 == team2:
        raise ValueError("Team 1 and Team 2 must be different.")
    for t in (team1, team2):
        if t not in bundle["teams"]:
            raise ValueError(f"Unknown team: {t}")
    if toss_winner not in (team1, team2):
        raise ValueError("Toss winner must be one of the two selected teams.")
    if str(toss_decision).lower() not in ("bat", "field"):
        raise ValueError("Toss decision must be 'bat' or 'field'.")

    state, model, feats = bundle["state"], bundle["model"], bundle["features"]
    f = state.features(team1, team2, venue, toss_winner, toss_decision)
    x = pd.DataFrame([f])[feats]
    p1 = float(model.predict_proba(x)[0, 1])

    # model-agnostic local explanation: replace one feature at a time by its training average
    base = pd.DataFrame([bundle["baseline_row"]])[feats]
    contrib = []
    for c in feats:
        xb = x.copy()
        xb[c] = base[c].values
        contrib.append({"feature": c, "label": FEATURE_LABELS[c], "value": float(x[c].iloc[0]),
                        "effect_on_team1": p1 - float(model.predict_proba(xb)[0, 1])})
    contrib = sorted(contrib, key=lambda r: -abs(r["effect_on_team1"]))
    conf, margin = confidence_label(p1)
    return {"team1": team1, "team2": team2, "venue": venue, "toss_winner": toss_winner,
            "toss_decision": toss_decision, "p_team1": p1, "p_team2": 1 - p1,
            "favourite": team1 if p1 >= 0.5 else team2, "confidence": conf, "margin": margin,
            "features": f, "contributions": contrib, "model_name": bundle["name"],
            "h2h": state.h2h_record(team1, team2), "venue_rec1": state.venue_record(team1, venue),
            "venue_rec2": state.venue_record(team2, venue),
            "elo": (state._elo(team1), state._elo(team2)),
            "form": (list(state.form.get(team1, [])), list(state.form.get(team2, [])))}
