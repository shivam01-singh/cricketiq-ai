"""End-to-end orchestration: load -> features -> train -> evaluate -> save / load artefacts."""
from __future__ import annotations

import json
import time

import joblib

from .config import MODELS
from .data_loader import load_data, real_data_available
from .feature_engineering import batting_innings, bowling_innings, phase_stats
from .match_prediction import train_match_model
from .player_clustering import build_player_intelligence
from .player_prediction import train_player_models

FILES = {"match": "match_model.joblib", "player": "player_models.joblib",
         "intel": "player_intelligence.joblib", "tables": "tables.joblib"}


def artifacts_exist() -> bool:
    return all((MODELS / f).exists() for f in FILES.values())


def train_all(force_demo: bool = False, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    log("[1/6] Loading data ...")
    matches, deliv, source = load_data(force_demo)
    log(f"      {source['mode']} | {source['n_matches']} matches | {source['n_deliveries']} deliveries")
    log("[2/6] Building player innings tables ...")
    bat, bowl = batting_innings(deliv, matches), bowling_innings(deliv, matches)
    phase = phase_stats(deliv)
    log("[3/6] Training match-outcome models (chronological split) ...")
    match = train_match_model(matches)
    log(f"      selected: {match['name']}  |  test acc {match['selected_metrics']['accuracy']:.3f}"
        f"  AUC {match['selected_metrics']['roc_auc']:.3f}")
    log("[4/6] Training player-performance models ...")
    player = train_player_models(bat, bowl)
    log("[5/6] Player ranking + K-Means clustering ...")
    intel = build_player_intelligence(bat, bowl)
    tables = {"matches": matches, "bat": bat, "bowl": bowl, "phase": phase, "source": source}
    log("[6/6] Saving artefacts to models/ ...")
    for key, obj in (("match", match), ("player", player), ("intel", intel), ("tables", tables)):
        joblib.dump(obj, MODELS / FILES[key], compress=3)
    summary = {
        "source": source, "trained_seconds": round(time.time() - t0, 1),
        "match_model": {"selected": match["name"],
                        "test": {k: v for k, v in match["selected_metrics"].items()
                                 if k not in ("fpr", "tpr", "confusion")},
                        "comparison": match["comparison"].round(4).to_dict("records")},
        "player_models": {k: player[k]["table"].round(4).to_dict("records")
                          for k in ("bat_runs", "bat_sr", "bat_cat", "bowl_wkts", "bowl_econ")},
        "clustering": {"batters_k": intel["cluster_bat"]["best_k"],
                       "batters_silhouette": round(intel["cluster_bat"]["silhouette"], 4),
                       "bowlers_k": intel["cluster_bowl"]["best_k"],
                       "bowlers_silhouette": round(intel["cluster_bowl"]["silhouette"], 4)},
    }
    (MODELS / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Done in {summary['trained_seconds']}s.")
    return {"match": match, "player": player, "intel": intel, "tables": tables}


def load_artifacts(auto_train: bool = True) -> dict:
    if not artifacts_exist():
        if not auto_train:
            raise FileNotFoundError("Models not trained yet. Run:  python train.py")
        return train_all(verbose=False)
    art = {k: joblib.load(MODELS / f) for k, f in FILES.items()}
    # models trained on demo data become stale the moment real data is dropped into data/raw/
    if auto_train and real_data_available() and art["tables"]["source"]["mode"] == "DEMO":
        return train_all(verbose=False)
    return art
