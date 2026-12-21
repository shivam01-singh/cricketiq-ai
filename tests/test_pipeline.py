"""Automated checks:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.data_loader import generate_demo_data
from src.feature_engineering import (MATCH_FEATURES, add_history_features, batting_innings,
                                     bowling_innings, build_match_dataset, feature_columns)
from src.match_prediction import predict_match, train_match_model
from src.model_evaluation import binary_metrics, chrono_split, regression_metrics
from src.player_clustering import build_player_intelligence
from src.player_prediction import BAT_TARGETS, predict_batter, predict_bowler, train_player_models


@pytest.fixture(scope="module")
def data():
    m, d = generate_demo_data(seed=7)
    m = m[m["season"] <= 2020].reset_index(drop=True)          # smaller, faster
    d = d[d["match_id"].isin(m["id"])].reset_index(drop=True)
    return m, d


@pytest.fixture(scope="module")
def trained(data):
    m, d = data
    bat, bowl = batting_innings(d, m), bowling_innings(d, m)
    return {"m": m, "bat": bat, "bowl": bowl, "match": train_match_model(m),
            "player": train_player_models(bat, bowl), "intel": build_player_intelligence(bat, bowl)}


def test_demo_data_schema(data):
    m, d = data
    assert {"team1", "team2", "winner", "venue", "toss_winner", "date"} <= set(m.columns)
    assert (m["winner"].isin(m["team1"]) | m["winner"].isin(m["team2"])).all()
    assert d["inning"].isin([1, 2]).all() and d["over"].between(1, 20).all()


def test_chronological_split_order():
    tr, va, te = chrono_split(100)
    assert tr.stop == va.start and va.stop == te.start and te.stop == 100


def test_match_features_have_no_leakage(data):
    """Features of match i must not change if the result of match i is altered."""
    m, _ = data
    X1, _, _, _ = build_match_dataset(m)
    m2 = m.copy()
    i = 50
    m2.loc[i, "winner"] = m2.loc[i, "team2"] if m2.loc[i, "winner"] == m2.loc[i, "team1"] else m2.loc[i, "team1"]
    X2, _, _, _ = build_match_dataset(m2)
    pd.testing.assert_series_equal(X1.iloc[i], X2.iloc[i])          # same row: unaffected by own result
    assert not X1.iloc[i + 1:].equals(X2.iloc[i + 1:])             # later rows legitimately change


def test_player_history_excludes_current_row(data):
    m, d = data
    bat = batting_innings(d, m)
    f = add_history_features(bat, "batter", "bowling_team", "venue", BAT_TARGETS)
    one = f[f["batter"] == f["batter"].iloc[0]].reset_index(drop=True)
    expected = one["runs"].expanding().mean().shift()
    np.testing.assert_allclose(one["runs_avg"].iloc[1:], expected.iloc[1:], rtol=1e-9)


def test_match_model_reports_real_metrics(trained):
    b = trained["match"]
    sm = b["selected_metrics"]
    assert 0 <= sm["accuracy"] <= 1 and 0 <= sm["roc_auc"] <= 1
    assert len(b["comparison"]) >= 2 and b["comparison"]["selected"].sum() == 1
    cm = np.array(sm["confusion"])
    assert cm.sum() == b["n_test"]


def test_predict_match_valid_and_invalid(trained):
    b = trained["match"]
    t1, t2 = b["teams"][:2]
    p = predict_match(b, t1, t2, b["venues"][0], t1, "bat")
    assert abs(p["p_team1"] + p["p_team2"] - 1) < 1e-9 and 0 <= p["p_team1"] <= 1
    assert {c["feature"] for c in p["contributions"]} == set(MATCH_FEATURES)
    with pytest.raises(ValueError):
        predict_match(b, t1, t1, b["venues"][0], t1, "bat")
    with pytest.raises(ValueError):
        predict_match(b, t1, t2, b["venues"][0], "Nobody FC", "bat")
    with pytest.raises(ValueError):
        predict_match(b, t1, t2, b["venues"][0], t1, "dance")


def test_player_predictions(trained):
    pl, bat, bowl, m = trained["player"], trained["bat"], trained["bowl"], trained["match"]
    p = predict_batter(pl, bat, bat["batter"].iloc[0], m["teams"][1], m["venues"][0], 1)
    assert p["exp_runs"] >= 0 and abs(sum(p["category_probs"].values()) - 1) < 1e-6
    w = predict_bowler(pl, bowl, bowl["bowler"].iloc[0], m["teams"][1], m["venues"][0], 2)
    assert w["exp_wkts"] >= 0 and w["exp_econ"] > 0
    with pytest.raises(ValueError):
        predict_batter(pl, bat, "Nobody", m["teams"][1], m["venues"][0], 1)


def test_player_model_tables_include_baseline(trained):
    t = trained["player"]["bat_runs"]["table"]
    assert "Baseline (career average)" in set(t["model"]) and t["selected"].sum() == 1
    assert set(feature_columns(BAT_TARGETS)) <= set(trained["player"]["bat_runs"]["features"])


def test_clustering_justified_by_diagnostics(trained):
    c = trained["intel"]["cluster_bat"]
    assert {"k", "inertia", "silhouette"} <= set(c["diagnostics"].columns)
    assert -1 <= c["silhouette"] <= 1 and 3 <= c["best_k"] <= 6
    assert c["players"]["group"].notna().all()


def test_metric_functions():
    m = binary_metrics([0, 1, 1, 0], [0.2, 0.8, 0.6, 0.4])
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0
    r = regression_metrics([1, 2, 3], [1, 2, 3])
    assert r["mae"] == 0 and r["r2"] == 1
