"""Player performance prediction (regression + classification) with leakage-free history features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .feature_engineering import add_history_features, feature_columns
from .model_evaluation import chrono_split, multiclass_metrics, regression_metrics

BAT_TARGETS = ["runs", "sr", "balls", "pos"]
BOWL_TARGETS = ["wkts", "econ", "balls"]
CATEGORIES = ["Low (<15)", "Medium (15-34)", "High (35+)"]


def _regressors():
    r = {
        "Ridge Regression": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=8, max_features=0.6,
                                               random_state=SEED, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                                max_iter=150, random_state=SEED),
    }
    try:
        from xgboost import XGBRegressor
        r["XGBoost"] = XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                    random_state=SEED, n_jobs=1)
    except Exception:
        pass
    return r


def _fit_regression(df: pd.DataFrame, feats: list, target: str, baseline_col: str, mask=None) -> dict:
    d = (df if mask is None else df[mask]).reset_index(drop=True)
    X, y = d[feats], d[target]
    tr, va, te = chrono_split(len(d))
    rows, fitted, preds = [], {}, {}
    base_test = d[baseline_col].iloc[te]
    mb = regression_metrics(y.iloc[te], base_test)
    rows.append({"model": "Baseline (career average)", "val_rmse": regression_metrics(
        y.iloc[va], d[baseline_col].iloc[va])["rmse"], "test_mae": mb["mae"], "test_rmse": mb["rmse"],
        "test_r2": mb["r2"]})
    for name, est in _regressors().items():
        m = clone(est).fit(X.iloc[tr], y.iloc[tr])
        pv, pt = m.predict(X.iloc[va]), m.predict(X.iloc[te])
        mt = regression_metrics(y.iloc[te], pt)
        rows.append({"model": name, "val_rmse": regression_metrics(y.iloc[va], pv)["rmse"],
                     "test_mae": mt["mae"], "test_rmse": mt["rmse"], "test_r2": mt["r2"]})
        fitted[name], preds[name] = m, pt
    table = pd.DataFrame(rows)
    best = table[table["model"].isin(fitted)].sort_values("val_rmse").iloc[0]["model"]
    table["selected"] = table["model"].eq(best)
    final = clone(_regressors()[best]).fit(X, y)
    return {"model": final, "name": best, "table": table, "features": feats, "target": target,
            "test_actual": y.iloc[te].tolist()[:400], "test_pred": [float(v) for v in preds[best]][:400],
            "n": len(d)}


def _fit_category(df: pd.DataFrame, feats: list) -> dict:
    d = df.reset_index(drop=True)
    y = pd.cut(d["runs"], [-1, 14, 34, 10_000], labels=CATEGORIES).astype(str)
    X = d[feats]
    tr, va, te = chrono_split(len(d))
    cands = {
        "Majority-class baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=10, random_state=SEED,
                                                n_jobs=-1, class_weight="balanced"),
    }
    rows, fitted = [], {}
    from sklearn.metrics import f1_score
    for n_, est in cands.items():
        m = clone(est).fit(X.iloc[tr], y.iloc[tr])
        mv = f1_score(y.iloc[va], m.predict(X.iloc[va]), average="macro", zero_division=0)
        mt = multiclass_metrics(y.iloc[te], m.predict(X.iloc[te]), CATEGORIES)
        rows.append({"model": n_, "val_f1_macro": mv, "test_accuracy": mt["accuracy"],
                     "test_precision": mt["precision_macro"], "test_recall": mt["recall_macro"],
                     "test_f1": mt["f1_macro"]})
        fitted[n_] = (m, mt)
    table = pd.DataFrame(rows)
    best = table[table["model"] != "Majority-class baseline"].sort_values("val_f1_macro",
                                                                          ascending=False).iloc[0]["model"]
    table["selected"] = table["model"].eq(best)
    final = clone(cands[best]).fit(X, y)
    return {"model": final, "name": best, "table": table, "features": feats,
            "confusion": fitted[best][1]["confusion"], "labels": CATEGORIES}


def train_player_models(bat: pd.DataFrame, bowl: pd.DataFrame) -> dict:
    bf = add_history_features(bat, "batter", "bowling_team", "venue", BAT_TARGETS)
    wf = add_history_features(bowl, "bowler", "batting_team", "venue", BOWL_TARGETS)
    bfeats, wfeats = feature_columns(BAT_TARGETS), feature_columns(BOWL_TARGETS)
    out = {
        "bat_runs": _fit_regression(bf, bfeats, "runs", "runs_avg"),
        "bat_sr": _fit_regression(bf, bfeats, "sr", "sr_avg", mask=bf["balls"] >= 6),
        "bat_cat": _fit_category(bf, bfeats),
        "bowl_wkts": _fit_regression(wf, wfeats, "wkts", "wkts_avg"),
        "bowl_econ": _fit_regression(wf, wfeats, "econ", "econ_avg", mask=wf["balls"] >= 6),
        "glob_bat": {t: (float(bat[t].mean()), float(bat[t].std())) for t in BAT_TARGETS},
        "glob_bowl": {t: (float(bowl[t].mean()), float(bowl[t].std())) for t in BOWL_TARGETS},
    }
    return out


# --------------------------------------------------------------------------- inference
def _inference_row(hist, id_col, player, opp_col, opp, venue, inning, targets, glob):
    p = hist[hist[id_col] == player]
    if p.empty:
        raise ValueError(f"No history for player '{player}'.")
    new = {c: np.nan for c in p.columns}
    new.update({id_col: player, opp_col: opp, "venue": venue, "date": pd.Timestamp("2100-01-01"),
                "match_id": 10 ** 9, "inning": inning})
    ph = pd.concat([p, pd.DataFrame([new])], ignore_index=True)
    f = add_history_features(ph, id_col, opp_col, "venue", targets, glob=glob)
    return f.iloc[[-1]]


def predict_batter(bundle: dict, bat_hist: pd.DataFrame, player: str, opp: str, venue: str,
                   inning: int = 1) -> dict:
    row = _inference_row(bat_hist, "batter", player, "bowling_team", opp, venue, inning,
                         BAT_TARGETS, bundle["glob_bat"])
    feats = bundle["bat_runs"]["features"]
    X = row[feats]
    cat = bundle["bat_cat"]
    probs = cat["model"].predict_proba(row[cat["features"]])[0]
    probs = dict(zip(cat["model"].classes_, probs))
    p = bat_hist[bat_hist["batter"] == player]
    vs = p[p["bowling_team"] == opp]
    at = p[p["venue"] == venue]
    return {
        "player": player, "opposition": opp, "venue": venue, "inning": inning,
        "exp_runs": float(max(0.0, bundle["bat_runs"]["model"].predict(X)[0])),
        "exp_sr": float(max(0.0, bundle["bat_sr"]["model"].predict(row[bundle["bat_sr"]["features"]])[0])),
        "category": max(probs, key=probs.get),
        "category_probs": {k: float(probs.get(k, 0.0)) for k in CATEGORIES},
        "mae_runs": float(bundle["bat_runs"]["table"].query("selected")["test_mae"].iloc[0]),
        "model_runs": bundle["bat_runs"]["name"], "model_sr": bundle["bat_sr"]["name"],
        "model_cat": cat["name"],
        # calculated directly from statistics (NOT model outputs)
        "stats": {"innings": int(len(p)), "career_avg": float(p["runs"].sum() / max(p["dismissed"].sum(), 1)),
                  "career_sr": float(p["runs"].sum() / max(p["balls"].sum(), 1) * 100),
                  "career_rpi": float(p["runs"].mean()), "last5_avg": float(p["runs"].tail(5).mean()),
                  "innings_vs_opp": int(len(vs)), "avg_vs_opp": float(vs["runs"].mean()) if len(vs) else None,
                  "innings_at_venue": int(len(at)), "avg_at_venue": float(at["runs"].mean()) if len(at) else None},
    }


def predict_bowler(bundle: dict, bowl_hist: pd.DataFrame, player: str, opp: str, venue: str,
                   inning: int = 1) -> dict:
    row = _inference_row(bowl_hist, "bowler", player, "batting_team", opp, venue, inning,
                         BOWL_TARGETS, bundle["glob_bowl"])
    p = bowl_hist[bowl_hist["bowler"] == player]
    vs = p[p["batting_team"] == opp]
    return {
        "player": player, "opposition": opp, "venue": venue, "inning": inning,
        "exp_wkts": float(max(0.0, bundle["bowl_wkts"]["model"].predict(row[bundle["bowl_wkts"]["features"]])[0])),
        "exp_econ": float(max(0.0, bundle["bowl_econ"]["model"].predict(row[bundle["bowl_econ"]["features"]])[0])),
        "mae_wkts": float(bundle["bowl_wkts"]["table"].query("selected")["test_mae"].iloc[0]),
        "model_wkts": bundle["bowl_wkts"]["name"], "model_econ": bundle["bowl_econ"]["name"],
        "stats": {"innings": int(len(p)), "career_wkts_per_inn": float(p["wkts"].mean()),
                  "career_econ": float(p["runs"].sum() * 6 / max(p["balls"].sum(), 1)),
                  "last5_wkts": float(p["wkts"].tail(5).mean()),
                  "innings_vs_opp": int(len(vs)),
                  "wkts_vs_opp": float(vs["wkts"].mean()) if len(vs) else None,
                  "econ_vs_opp": float(vs["runs"].sum() * 6 / max(vs["balls"].sum(), 1)) if len(vs) else None},
    }
